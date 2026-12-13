"""Обучаемый отбор, ранжирование и уточнение первых позиций.

Назначение:
    Передавать между моделями оценки на последующих временных срезах.
Поддерживаемые форматы:
    Текстовые модели LightGBM, параметры JSON, пакеты кандидатов Parquet.
Зависимости:
    LightGBM, NumPy, DuckDB и tqdm.
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from tqdm import tqdm

from ..config import DAY, RANKING_DAYS, RERANK_DAYS, RETRIEVAL_DAYS, RETRIEVAL_K, TOP_K
from ..data.storage import Store, file_info, path_sql, timed
from ..retrieval import CandidateGenerator
from .features import FEATURES, RANK, REFINE, RETRIEVE, context_sql, matrix

CALENDAR = {
    RETRIEVE: RETRIEVAL_DAYS,
    RANK: RANKING_DAYS,
    REFINE: RERANK_DAYS,
}
NEGATIVE_STRIDE = 12
TRUNCATION_MARGIN = 3
BLEND_WEIGHTS = (1, 1, 2)


def positions(qid: np.ndarray, item_id: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Найти позицию в группе с разрешением равенства по item_id."""
    if not len(score):
        return np.empty(0, dtype=np.int32)
    order = np.lexsort((item_id, -score, qid))
    index = np.arange(len(order), dtype=np.int32)
    starts = np.flatnonzero(np.diff(qid[order], prepend=0))
    result = np.empty_like(index)
    result[order] = index - np.repeat(starts, np.diff(starts, append=len(order))) + 1
    return result


class Cascade:
    """Последовательно обучает модели на непересекающихся временных окнах.

    Args:
        store: Таблицы данных и кэш.

    Attributes:
        store: Подключение DuckDB и настройки.
        models: Модели по названиям этапов.
        model_id: Версия и сведения о файлах для кэша предсказаний.

    Raises:
        ValueError: Запрошено обучение на проверочном наборе или несовместимая модель.
        FileNotFoundError: В папке переноса нет модели.
    """

    def __init__(self, store: Store):
        self.store = store
        self.models = {}
        self.model_id = ""
        self._release = store.config.models / "current" / store.config.version

    def _signature(self) -> dict:
        cfg = self.store.config
        return dict(
            version=cfg.version,
            features=FEATURES,
            lookback=cfg.lookback,
            gap=cfg.gap,
            neighbors=cfg.neighbors,
            seed_items=cfg.seed_items,
            local_pool=cfg.local_pool,
            global_pool=cfg.global_pool,
            trend_pool=cfg.trend_pool,
            contact_pool=cfg.contact_pool,
            session_pool=cfg.session_pool,
            session_hours=cfg.session_hours,
            rerank_size=cfg.rerank_size,
            rounds=cfg.rounds,
            seeds=cfg.model_seeds,
            leaves=cfg.leaves,
            min_leaf=cfg.min_leaf,
            learning_rate=cfg.learning_rate,
        )

    def predict(self, cut: int, params: dict, paths: list[str]) -> dict:
        """Сохранить позиции каждого этапа для подсчёта метрик и выдачи."""
        for stage in CALENDAR:
            paths = self.transform(stage, paths, params, cut)
            self.store.db.read_parquet(paths).create_view(stage, replace=True)
        return dict(params, model=self.model_id, blend=list(BLEND_WEIGHTS))

    def _sample(self, stage: str, paths: list[str]) -> tuple:
        """Получить один обучающий день с сохранением групп запроса.

        В выборку первой модели входят все целевые пары и часть
        отрицательных. Остальные модели видят реальную выдачу предыдущего
        этапа, включая наиболее конкурентные отрицательные примеры.
        """
        db = self.store.db
        db.read_parquet(paths).create_view("training", replace=True)
        sample = ""
        if stage == RETRIEVE:
            seed = self.store.config.seed
            sample = (
                f"WHERE target = 1 OR hash(qid, item_id, {seed}) "
                f"% {NEGATIVE_STRIDE} = 0"
            )
        names = FEATURES[stage]
        rows = db.sql(f"""
            WITH marked AS (
                SELECT c.*, (l.item_id IS NOT NULL)::INT AS target
                FROM training c JOIN queries q USING (qid)
                LEFT JOIN labels l USING (request_id, item_id)
            )
            SELECT qid, target, {", ".join(names)}
            FROM marked {sample}
            QUALIFY max(target) OVER (PARTITION BY qid) = 1
            ORDER BY qid, item_id
        """).fetchnumpy()
        sizes = np.unique(rows["qid"], return_counts=True)[1]
        return matrix(rows, names), rows["target"], sizes

    def _train(self, stage: str, days: list[tuple]) -> lgb.Booster:
        cfg = self.store.config
        sizes = np.concatenate([day[2] for day in days])
        print(f"{stage} – {len(sizes):,} групп, {sum(sizes):,} пар")
        pairwise = stage == RANK
        train = lgb.Dataset(
            [day[0] for day in days],
            label=np.concatenate([day[1] for day in days]),
            group=sizes if pairwise else None,
            feature_name=FEATURES[stage],
        )
        settings = {
            "objective": "lambdarank" if pairwise else "binary",
            "lambdarank_truncation_level": TOP_K + TRUNCATION_MARGIN,
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.leaves,
            "min_data_in_leaf": cfg.min_leaf,
            "num_threads": cfg.threads,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            **cfg.model_seeds,
        }
        return lgb.train(settings, train, num_boost_round=cfg.rounds)

    def fit(self, generator: CandidateGenerator) -> None:
        """Каждая следующая модель учится только на более поздних днях."""
        if self.store.source.name != "public_dataset":
            raise ValueError("Для обучения нужен public_dataset")
        history = file_info(self.store.source / "history.parquet")
        manifest = {
            "history": history,
            "signature": self._signature(),
            "calendar": {name: list(days) for name, days in CALENDAR.items()},
        }
        folder = self.store.variant("cascade", "ranker", manifest)
        for stage, calendar in CALENDAR.items():
            path = folder / f"{stage}.txt"
            if not path.exists():
                samples = []
                for day in calendar:
                    cut = -day * DAY
                    with timed(f"{stage}, срез за {day} суток"):
                        params, paths = generator.build(cut)
                        for previous in self.models:
                            paths = self.transform(previous, paths, params, cut)
                        samples.append(self._sample(stage, paths))
                with timed(f"Обучение {stage}"):
                    model = self._train(stage, samples)
                    temp = path.with_suffix(".part")
                    model.save_model(str(temp))
                    temp.replace(path)
                del samples
            self.models[stage] = lgb.Booster(model_file=str(path))
            self.model_id = json.dumps(
                [file_info(folder / f"{name}.txt") for name in self.models]
            )
        self._publish(folder)

    def _publish(self, folder: Path) -> None:
        """Подготовить переносимую копию без локальных путей и обучающих таблиц."""
        self._release.mkdir(parents=True, exist_ok=True)
        for name in [f"{stage}.txt" for stage in CALENDAR] + ["params.json"]:
            target = self._release / name
            content = (folder / name).read_bytes()
            if not target.exists() or target.read_bytes() != content:
                temporary = target.with_suffix(".part")
                temporary.write_bytes(content)
                temporary.replace(target)
        self.load()

    def load(self) -> None:
        """Загрузить три модели и проверить порядок признаков без открытого набора."""
        meta = self._release / "params.json"
        if not meta.exists():
            raise FileNotFoundError(
                "Нужны обученные модели в models/current. См. README."
            )
        signature = json.loads(meta.read_text(encoding="utf-8"))["signature"]
        if signature != self._signature():
            raise ValueError("Проверьте версию модели и параметры в Config")
        files = []
        for stage, names in FEATURES.items():
            path = self._release / f"{stage}.txt"
            model = lgb.Booster(model_file=str(path))
            if model.feature_name() != names:
                raise ValueError(f"Изменилась схема признаков {stage}")
            self.models[stage] = model
            files.append(file_info(path))
        self.model_id = json.dumps(files)
        print(f"Каскад загружен из {self._release}")

    def transform(
        self, stage: str, paths: list[str], params: dict, cut: int
    ) -> list[str]:
        """Оценить пакеты и передать ограниченный список следующей модели."""
        cfg = self.store.config
        limits = {RETRIEVE: RETRIEVAL_K, RANK: cfg.rerank_size, REFINE: TOP_K}
        key = dict(params, model=self.model_id, k=limits[stage])
        if stage == REFINE:
            key["blend"] = list(BLEND_WEIGHTS)
        folder = self.store.variant(cut, stage, key)
        results = []
        for index, filename in enumerate(tqdm(paths, desc=stage, unit="пакет")):
            name = f"{stage}_{index:05}"
            output = folder / f"{name}.parquet"
            if not output.exists():
                self._score(stage, Path(filename), limits[stage], folder, name)
            results.append(str(output))
        return results

    def _score(
        self, stage: str, path: Path, limit: int, folder: Path, name: str
    ) -> None:
        """Применить модель к пакету и сохранить лучшие позиции.

        LambdaRank учится независимо от балла отбора. Последний этап
        получает прогнозы обоих предшественников и контекст их списков.
        Для сортировки используется взвешенная сумма исходных оценок.
        """
        db = self.store.db
        features = FEATURES[stage]
        rows = db.sql(f"""
            SELECT qid, item_id, {", ".join(features)} FROM {path_sql(path)}
        """).fetchnumpy()
        score = np.empty(0)
        if len(rows["qid"]):
            score = self.models[stage].predict(
                matrix(rows, features),
                raw_score=True,
                num_threads=self.store.config.threads,
            )
            if stage == REFINE:
                score = np.average(
                    [rows["retrieval_score"], rows["ranking_score"], score],
                    axis=0,
                    weights=BLEND_WEIGHTS,
                )
        order = positions(rows["qid"], rows["item_id"], score)
        keep = order <= limit
        db.register(
            "predictions",
            {
                "qid": rows["qid"][keep],
                "item_id": rows["item_id"][keep],
                "score": score[keep],
                "pos": order[keep],
            },
        )
        del rows
        sql = context_sql(stage, path)
        self.store.parquet(folder, name, sql, quiet=True)
        db.unregister("predictions")
