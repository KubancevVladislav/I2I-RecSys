"""Подготовка временных срезов истории объявлений.

Назначение:
    Восстановить каталог, спрос, запросы и исключения до расчёта признаков.
Поддерживаемые форматы:
    Исходные и промежуточные таблицы Parquet.
Зависимости:
    DuckDB через хранилище проекта.
Примечания:
    В историческом срезе доступны только наблюдавшиеся объявления.
"""

from ..config import ANCHOR_WINDOW, DAY, TEST_CUT, VALID_CUT
from .storage import Store, file_info, path_sql


class SnapshotBuilder:
    """Разделяет доступные события и будущую разметку.

    Args:
        store: Подключение и кэш выбранного набора.

    Attributes:
        store: Доступ к таблицам и параметрам.
        history: Имя, размер и время изменения файла событий.
    """

    def __init__(self, store: Store):
        self.store = store
        self.history = file_info(store.source / "history.parquet")

    def snapshot(self, cut: int) -> dict:
        """Получить спрос, метаданные и список доступных на срезе объявлений."""
        source = self.store.source
        db = self.store.db
        days = self.store.config.lookback
        params = {"history": self.history, "days": days}
        folder = self.store.variant(cut, "statistics", params)
        self.store.parquet(
            folder,
            "recent",
            f"""
            SELECT user_id, item_id, event_type AS kind, event_time_offset_us AS t,
                   microcat_id AS cat, region_id AS reg, location_id AS loc
            FROM history
            WHERE event_time_offset_us >= {cut - days * DAY}
              AND event_time_offset_us < {cut}
        """,
        )
        self.store.parquet(
            folder,
            "stats",
            f"""
            SELECT item_id, max((t, cat, reg, loc)) AS last_event,
                   count(*)::INT AS activity,
                   count(*) FILTER (kind = 'favorite')::INT AS likes,
                   count(*) FILTER (kind = 'first_text_message')::INT AS contacts,
                   count(*) FILTER (t >= {cut - DAY})::INT AS daily,
                   count(*) FILTER (t >= {cut - ANCHOR_WINDOW})::INT AS fresh,
                   min(t) AS first_time, max(t) AS last_time
            FROM recent GROUP BY item_id
        """,
        )
        if cut == TEST_CUT:
            params["catalog"] = file_info(source / "catalog.parquet")
            db.execute("""
                CREATE OR REPLACE TEMP VIEW inventory AS
                SELECT item_id, microcat_id AS cat, region_id AS reg, location_id AS loc
                FROM catalog WHERE region_id IS NOT NULL
            """)
            hot_query = """
                SELECT i.*, s.* EXCLUDE (item_id, last_event)
                FROM inventory i JOIN stats s USING (item_id)
            """
        else:
            db.execute("""
                CREATE OR REPLACE TEMP VIEW inventory AS
                SELECT item_id, last_event[2] AS cat, last_event[3] AS reg,
                       last_event[4] AS loc FROM stats WHERE last_event[3] IS NOT NULL
            """)
            hot_query = """
                SELECT item_id, last_event[2] AS cat, last_event[3] AS reg,
                       last_event[4] AS loc, * EXCLUDE (item_id, last_event)
                FROM stats WHERE last_event[3] IS NOT NULL
            """
        folder = self.store.variant(cut, "inventory", params)
        self.store.parquet(
            folder,
            "hot",
            f"""
            SELECT *, (activity + {days} * daily + {DAY // ANCHOR_WINDOW} * fresh
                        + {days} * (likes + contacts)) AS popularity
            FROM ({hot_query})
        """,
        )
        return params

    def request_set(
        self, cut: int, params: dict, extra: bool = False
    ) -> tuple[dict, int]:
        """Восстановить запросы до разметки или прочитать текущие из Parquet.

        В историческом расчёте группы с пустым множеством целей не входят
        в среднее. Они пропускаются целиком. Метки не влияют на состав
        кандидатов внутри запроса. Все опоры сохраняются в anchors.
        """
        source = self.store.source
        db = self.store.db
        config = self.store.config
        if cut == TEST_CUT:
            name = "requests_extra" if extra else "requests"
            path = source / f"{name}.parquet"
            params = dict(params, requests=file_info(path))
            if extra:
                params["main"] = file_info(source / "requests.parquet")
            skip = "ANTI JOIN requests USING (request_id)" if extra else ""
            query = f"""
                SELECT request_id, user_id, anchor_item_id AS anchor,
                       anchor_view_offset_us AS viewed, cat, reg, loc AS home
                FROM {path_sql(path)} r
                {skip}
                LEFT JOIN inventory ON r.anchor_item_id = item_id
            """
        else:
            sample = ""
            if cut == VALID_CUT:
                params = dict(
                    params,
                    split=config.valid_split,
                    seed=config.seed,
                    labeled_only=True,
                )
                sample = f"AND hash(user_id, {config.seed}) % {config.valid_split} = 0"
            query = f"""
                SELECT concat('r_', user_id, '_', item_id) AS request_id,
                       user_id, item_id AS anchor, t AS viewed, i.cat, i.reg,
                       i.loc AS home
                FROM recent r JOIN inventory i USING (item_id)
                WHERE t >= {cut - ANCHOR_WINDOW} AND kind = 'view' {sample}
                QUALIFY row_number() OVER (
                    PARTITION BY user_id, i.cat, i.reg ORDER BY t DESC, item_id
                ) = 1
            """
        folder = self.store.variant(cut, "queries", params)
        self.store.parquet(folder, "anchors", query)
        log = self.store.variant("all", "messages", {"history": self.history})
        self.store.parquet(
            log,
            "messages",
            """
            SELECT user_id, item_id, event_time_offset_us AS sent_at
            FROM history WHERE event_type = 'first_text_message'
        """,
        )
        self.store.parquet(
            folder,
            "blocked",
            f"""
            SELECT DISTINCT user_id, item_id
            FROM messages SEMI JOIN anchors USING (user_id) WHERE sent_at < {cut}
        """,
        )
        if cut != TEST_CUT:
            self.store.parquet(
                folder,
                "labels",
                f"""
                WITH future AS (
                    SELECT DISTINCT user_id, item_id
                    FROM messages ANTI JOIN blocked USING (user_id, item_id)
                    WHERE sent_at >= {cut} AND sent_at < {cut + DAY}
                )
                SELECT request_id, f.item_id
                FROM future f JOIN inventory i USING (item_id)
                JOIN anchors a USING (user_id, cat, reg)
                WHERE f.item_id <> a.anchor
            """,
            )
        keep = "SEMI JOIN labels USING (request_id)" if cut != TEST_CUT else ""
        self.store.parquet(
            folder,
            "queries",
            f"""
            SELECT row_number() OVER (ORDER BY request_id)::INT AS qid, *
            FROM anchors {keep}
        """,
        )
        total = db.sql("SELECT count(*) FROM queries").fetchone()[0]
        print(f"Запросов в расчёте {total:,}")
        return params, total
