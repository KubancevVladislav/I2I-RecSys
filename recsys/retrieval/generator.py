"""Поиск объявлений по интересам покупателя, связям и спросу.

Назначение:
    Сформировать общий пул кандидатов до обучаемого отбора первых 100.
Поддерживаемые форматы:
    Исходные и промежуточные таблицы Parquet.
Зависимости:
    DuckDB, SciPy и tqdm.
"""

from pathlib import Path

from tqdm import tqdm

from ..config import HOUR
from ..data.snapshots import SnapshotBuilder
from ..data.storage import Store
from .demand import Demand
from .graph import SessionGraph
from .profile import PersonalProfile
from .sessions import PROFILE_PEERS, SessionNeighbors


class CandidateGenerator:
    """Объединяет источники, проверяет допуск и рассчитывает признаки.

    Args:
        store: Таблицы выбранного набора.

    Attributes:
        store: Подключение DuckDB и кэш срезов.
        snapshots: Построение каталога и запросов на момент прогноза.
    """

    def __init__(self, store: Store):
        self.store = store
        self.snapshots = SnapshotBuilder(store)

    def build(self, cut: int, extra: bool = False) -> tuple[dict, list[str]]:
        """Подготовить общий пул по пакетам, вернуть параметры и имена файлов."""
        store = self.store
        cfg = store.config
        shared = self.snapshots.snapshot(cut)
        params, total = self.snapshots.request_set(cut, shared, extra)
        if not total:
            return params, []
        PersonalProfile(store).build(store.variant(cut, "personal", params), cut)
        pools = dict(
            global_pool=cfg.global_pool,
            local_pool=cfg.local_pool,
            trend_pool=cfg.trend_pool,
            contact_pool=cfg.contact_pool,
        )
        demand = store.variant(cut, "demand", dict(shared, **pools))
        Demand(store).build(demand, cut)
        edge = dict(
            params,
            gap=cfg.gap,
            neighbors=cfg.neighbors,
            seed_items=cfg.seed_items,
            anchor_batch=cfg.anchor_batch,
        )
        SessionGraph(store).build(store.variant(cut, "graph", edge), cut)
        scope = dict(shared, hours=cfg.session_hours, partitions=cfg.partitions)
        settings = dict(
            edge,
            hours=cfg.session_hours,
            partitions=cfg.partitions,
            size=cfg.session_pool,
        )
        profiles = dict(settings, profile_peers=PROFILE_PEERS)
        SessionNeighbors(store).build(
            store.variant(cut, "knn", settings),
            store.variant(cut, "visits", scope),
            store.variant(cut, "profiles", profiles),
            cut,
        )
        params = dict(profiles, **pools, batch=cfg.batch)
        folder = store.variant(cut, "pool", params)
        paths = []
        for start in tqdm(range(0, total, cfg.batch), desc="Общий пул", unit="пакет"):
            path = self._batch(folder, start, cut)
            paths.append(str(path))
        return params, paths

    def _batch(self, folder: Path, start: int, cut: int) -> Path:
        """Ограничить соединения текущими запросами до добавления признаков."""
        stop = start + self.store.config.batch
        name = f"pool_{start:07}"
        path = folder / f"{name}.parquet"
        if path.exists():
            return path
        for table in (
            "queries",
            "personal",
            "affinity",
            "graph",
            "session_knn",
            "profile_knn",
        ):
            self.store.db.execute(f"""
                CREATE OR REPLACE TEMP VIEW b_{table} AS
                SELECT * FROM {table} WHERE qid > {start} AND qid <= {stop}
            """)
        return self.store.parquet(folder, name, self._features(cut), quiet=True)

    def _proposals(self) -> str:
        """Добавить популярные позиции в локации опоры и любимой локации."""
        cfg = self.store.config
        return f"""
            WITH preferred AS (
                SELECT qid, loc FROM b_affinity
                QUALIFY row_number() OVER (
                    PARTITION BY qid ORDER BY location_share DESC, loc
                ) = 1
            ), geo AS (
                SELECT qid, cat, reg, home AS loc FROM b_queries
                UNION
                SELECT qid, cat, reg, loc FROM b_queries JOIN preferred USING (qid)
            )
            SELECT qid, item_id FROM b_personal WHERE wrote = 0
            UNION
            SELECT qid, item_id FROM b_graph
            UNION
            SELECT qid, item_id FROM b_session_knn
            UNION
            SELECT qid, item_id FROM b_profile_knn
            UNION
            SELECT qid, item_id FROM b_queries JOIN popular USING (cat, reg)
            WHERE global_rank <= {cfg.global_pool} OR trend_rank <= {cfg.trend_pool}
               OR conversion_rank <= {cfg.contact_pool}
            UNION
            SELECT qid, item_id FROM geo JOIN popular USING (cat, reg, loc)
            WHERE local_rank <= {cfg.local_pool}
        """

    def _features(self, cut: int) -> str:
        """Фильтровать до отбора. Все времена измерены относительно среза."""
        return f"""
            WITH proposals AS ({self._proposals()}),
            allowed AS MATERIALIZED (
                SELECT b.qid, item_id, home, viewed
                FROM b_queries b JOIN proposals USING (qid)
                ANTI JOIN blocked USING (user_id, item_id)
                WHERE item_id <> anchor
            ), enriched AS MATERIALIZED (
                SELECT a.*, d.* EXCLUDE (item_id, loc, cat, reg),
                       coalesce(d.loc, p.loc) AS loc,
                       coalesce(views, 0) AS views, coalesce(saved, 0) AS saved,
                       coalesce(views_day, 0) AS views_day,
                       ({cut} - last_seen) / {HOUR} AS seen_age,
                       (last_seen - viewed) / {HOUR} AS relative_time,
                       ({cut} - last_save) / {HOUR} AS save_age,
                       (last_seen - first_seen) / {HOUR} AS span_hours,
                       dwell_seconds, recent_rank, quick_returns
                FROM allowed a
                LEFT JOIN b_personal p USING (qid, item_id)
                LEFT JOIN demand d USING (item_id)
            )
            SELECT e.* EXCLUDE (home, viewed),
                   (e.home = e.loc)::INT AS same_location,
                   ({cut} - viewed) / {HOUR} AS anchor_age,
                   graph_score, graph_rank, seed_count, shared, paired_contacts,
                   similarity, pair_gap, best_seed_rank, session_score, session_rank,
                   profile_score, profile_rank,
                   global_rank, local_rank, trend_rank, conversion_rank,
                   coalesce(location_views, 0) AS location_views,
                   coalesce(location_saves, 0) AS location_saves,
                   coalesce(location_contacts, 0) AS location_contacts,
                   coalesce(location_share, 0) AS location_share,
                   history_size, history_saves, history_contacts, history_day,
                   user_contact_rate,
                   views_day / greatest(history_day, 1) AS view_share,
                   (recent_rank IS NOT NULL)::INT + (graph_rank IS NOT NULL)::INT
                   + (session_rank IS NOT NULL)::INT
                   + (profile_rank IS NOT NULL)::INT
                   + (global_rank IS NOT NULL)::INT AS source_count
            FROM enriched e
            LEFT JOIN b_graph USING (qid, item_id)
            LEFT JOIN b_session_knn USING (qid, item_id)
            LEFT JOIN b_profile_knn USING (qid, item_id)
            LEFT JOIN popular p USING (item_id)
            LEFT JOIN context USING (qid)
            LEFT JOIN b_affinity l ON l.qid = e.qid AND l.loc = e.loc
        """
