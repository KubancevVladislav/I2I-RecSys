"""Подбор объявлений по похожим сессиям покупателей.

Назначение:
    Дополнить прямые переходы интересами других покупателей в той же группе.
Поддерживаемые форматы:
    События сессий и рекомендации по ним в Parquet.
Зависимости:
    DuckDB, NumPy, SciPy и tqdm.
Примечания:
    Сессия здесь означает фиксированное окно внутри микрокатегории и региона.
"""

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack
from tqdm import tqdm

from ..config import DAY, HOUR
from ..data.storage import Store

SESSION_PEERS = 48
PROFILE_PEERS = 120
VIEW_WEIGHT = 1
SAVE_WEIGHT = 3
CONTACT_WEIGHT = 6
USER_SHIFT = 32


def keep_strongest(scores: csr_matrix, limit: int) -> None:
    """Ограничить число соседей в каждой строке разреженной матрицы."""
    scores.sort_indices()
    for row in np.flatnonzero(np.diff(scores.indptr) > limit):
        start, stop = scores.indptr[row : row + 2]
        values = scores.data[start:stop]
        threshold = np.partition(values, -limit)[-limit]
        values[values < threshold] = 0
        remaining = limit - np.count_nonzero(values > threshold)
        values[np.flatnonzero(values == threshold)[remaining:]] = 0
    scores.eliminate_zeros()


def session_scores(
    events: dict, seeds: dict, limit: int, batch: int, neighbors: int
) -> dict:
    """Распространить интерес от истории запроса через похожие сессии.

    Повторы внутри сессии объединяются. Вес интереса растёт медленнее числа
    событий. Вклад популярных объявлений и длинных сессий снижен.
    Сессии самого покупателя исключены из числа соседей.
    """
    slots = (events["user_id"].astype(np.int64) << USER_SHIFT) + events["slot"]
    sessions, row = np.unique(slots, return_inverse=True)
    items, col = np.unique(events["item_id"], return_inverse=True)
    weight = events["weight"].astype(np.float32)
    visits = csr_matrix((weight, (row, col)), shape=(len(sessions), len(items)))
    visits.data = np.log1p(visits.data)
    visits.sort_indices()
    del slots, row, col

    qids, first, qrow = np.unique(seeds["qid"], return_index=True, return_inverse=True)
    col = np.searchsorted(items, seeds["seed"])
    popularity = np.bincount(visits.indices, minlength=len(items))
    weight = seeds["seed_weight"] / np.sqrt(popularity[col])
    intent = csr_matrix(
        (weight.astype(np.float32), (qrow, col)), shape=(len(qids), len(items))
    )
    buyers = seeds["user_id"][first]
    index = visits.T.tocsr()
    lengths = np.diff(visits.indptr)
    blocks = []
    for start in range(0, len(qids), batch):
        stop = start + batch
        peers = intent[start:stop] @ index
        rows = np.repeat(np.arange(start, min(stop, len(qids))), np.diff(peers.indptr))
        own = (sessions[peers.indices] >> USER_SHIFT) == buyers[rows]
        peers.data[own] = 0
        peers.data **= 2
        peers.data /= 1 + lengths[peers.indices]
        peers.eliminate_zeros()
        keep_strongest(peers, neighbors)
        result = peers @ visits
        keep_strongest(result, limit)
        blocks.append(result)
    matches = vstack(blocks, format="csr") if blocks else intent
    return {
        "qid": np.repeat(qids, np.diff(matches.indptr)),
        "item_id": items[matches.indices],
        "session_score": matches.data,
    }


class SessionNeighbors:
    """Ищет сессии с общими объявлениями и собирает их рекомендации.

    Args:
        store: Таблицы объявлений и недавних действий.

    Attributes:
        store: Доступ к данным и параметрам запуска.
    """

    def __init__(self, store: Store):
        self.store = store

    def build(self, folder: Path, shared: Path, profiles: Path, cut: int) -> None:
        """Считать группы независимо, сохраняя сессии целиком внутри части."""
        db = self.store.db
        cfg = self.store.config
        width = cfg.session_hours * HOUR
        slots = (cfg.lookback * DAY + width - 1) // width
        db.execute("""
            CREATE OR REPLACE TEMP TABLE regions AS
            SELECT cat, reg, row_number() OVER (ORDER BY cat, reg)::INT AS gid
            FROM (SELECT DISTINCT cat, reg FROM hot)
        """)
        self.store.parquet(
            shared,
            "visits",
            f"""
            WITH listed AS MATERIALIZED (
                SELECT item_id, gid FROM hot JOIN regions USING (cat, reg)
            )
            SELECT user_id, item_id,
                   (gid * {slots} + ({cut} - 1 - t) // {width})::INT AS slot,
                   CASE kind WHEN 'favorite' THEN {SAVE_WEIGHT}
                             WHEN 'first_text_message' THEN {CONTACT_WEIGHT}
                             ELSE {VIEW_WEIGHT} END::TINYINT AS weight,
                   gid % {cfg.partitions} AS part
            FROM recent JOIN listed USING (item_id)
            ORDER BY part
        """,
        )
        paths = []
        profile_paths = []
        for part in tqdm(range(cfg.partitions), desc="Похожие сессии", unit="часть"):
            name = f"session_{part}"
            path = folder / f"{name}.parquet"
            profile = profiles / f"profile_{part}.parquet"
            if not (path.exists() and profile.exists()):
                events = db.sql(f"""
                    SELECT * EXCLUDE (part) FROM visits WHERE part = {part}
                """).fetchnumpy()
                seeds = db.sql(f"""
                    SELECT g.qid, q.user_id, g.seed, g.seed_weight
                    FROM graph_seeds g JOIN regions USING (cat, reg)
                    JOIN queries q USING (qid)
                    SEMI JOIN hot h ON h.item_id = g.seed
                    WHERE gid % {cfg.partitions} = {part}
                    ORDER BY g.qid, g.seed
                """).fetchnumpy()
                if not path.exists():
                    self._write(path, events, seeds, "session", SESSION_PEERS)
                if not profile.exists():
                    events["slot"] //= slots
                    self._write(profile, events, seeds, "profile", PROFILE_PEERS)
                del events, seeds
            paths.append(str(path))
            profile_paths.append(str(profile))
        db.read_parquet(paths).create_view("session_knn", replace=True)
        db.read_parquet(profile_paths).create_view("profile_knn", replace=True)

    def _write(self, path: Path, events: dict, seeds: dict, source: str, peers: int):
        """Сохранить соседей из короткого окна или из всей истории спроса.

        Номер слота состоит из номера группы и смещения окна внутри неё.
        Целочисленное деление на число окон объединяет все сессии покупателя
        в группе. Этот сигнал помогает при возвращении к поиску в другой день.
        """
        db = self.store.db
        cfg = self.store.config
        scores = session_scores(events, seeds, cfg.session_pool + 1, cfg.batch, peers)
        db.register("matches", scores)
        self.store.parquet(
            path.parent,
            path.stem,
            f"""
                SELECT m.qid, m.item_id, session_score AS {source}_score,
                       row_number() OVER (
                           PARTITION BY qid ORDER BY session_score DESC, item_id
                       )::INT AS {source}_rank
                FROM matches m JOIN queries USING (qid)
                ANTI JOIN blocked USING (user_id, item_id)
                WHERE item_id <> anchor
                QUALIFY {source}_rank <= {cfg.session_pool}
                ORDER BY qid
            """,
            quiet=True,
        )
        db.unregister("matches")
