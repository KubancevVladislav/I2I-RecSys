"""Личный интерес покупателя к объявлениям и локациям на момент прогноза.

Назначение:
    Подготовить признаки объявления, локации и всей группы запроса.
Поддерживаемые форматы:
    История и промежуточные таблицы в Parquet.
Зависимости:
    DuckDB для агрегации событий, tqdm для контроля больших выборок.
"""

from math import ceil
from pathlib import Path

from tqdm import tqdm

from ..config import DAY, HOUR
from ..data.storage import Store

MICROSECONDS_PER_SECOND = 1_000_000
QUERIES_PER_PART = 75_000


class PersonalProfile:
    """Собирает профиль покупателя в микрокатегории и регионе запроса.

    Args:
        store: Хранилище с таблицами истории, каталога и запросов на срезе.

    Attributes:
        store: Подключение DuckDB и кэш результатов.
    """

    def __init__(self, store: Store) -> None:
        """Использовать хранилище текущего запуска."""
        self.store = store

    def build(self, folder: Path, cut: int) -> None:
        """Открыть таблицы personal, affinity и context для текущих запросов.

        Опора исключена из всех агрегатов. Контакты остаются в профиле,
        чтобы учитывать интерес к локации и частоту обращений к продавцам.
        При формировании выдачи их исключает общий фильтр кандидатов.

        Args:
            folder: Вариант кэша для выбранных запросов и среза.
            cut: Исключающая верхняя граница истории в микросекундах.
        """
        db = self.store.db
        total = db.sql("SELECT count(*) FROM queries").fetchone()[0]
        parts = max(1, ceil(total / QUERIES_PER_PART))
        if parts == 1:
            self.store.parquet(folder, "personal", self._personal_sql(cut))
        else:
            paths = []
            for part in tqdm(range(parts), desc="Профили", unit="часть"):
                name = f"personal_{part}_of_{parts}"
                where = f"WHERE hash(user_id) % {parts} = {part}"
                query = self._personal_sql(cut, where)
                path = self.store.parquet(folder, name, query, quiet=True)
                paths.append(str(path))
            db.read_parquet(paths).create_view("personal", replace=True)
        self._summaries(folder)

    @staticmethod
    def _personal_sql(cut: int, where: str = "") -> str:
        """Оценить длительность последнего просмотра по следующему событию.

        Для покупателей из запросов следующее действие определяется до
        фильтрации каталога, включая переходы в другие микрокатегории.
        Если после просмотра нет событий, граница среза служит маркером пропуска.
        Время просмотра опоры берётся из запроса. При равных
        отметках времени порядок фиксируют идентификатор и тип действия.
        quick_returns считает повторные просмотры за последний час.
        """
        return f"""
            WITH selected AS MATERIALIZED (
                SELECT qid, user_id, anchor, viewed, cat, reg FROM queries {where}
            ), events AS (
                SELECT user_id, item_id, event_time_offset_us AS t,
                       event_type = 'view' AS is_view,
                       event_type = 'favorite' AS is_save,
                       event_type = 'first_text_message' AS is_contact
                FROM history SEMI JOIN selected USING (user_id)
                WHERE event_time_offset_us < {cut}
            ), ordered AS (
                SELECT *, lead(t, 1, {cut}) OVER (
                    PARTITION BY user_id ORDER BY t, item_id, is_view DESC
                ) AS next_t
                FROM events
            ), actions AS MATERIALIZED (
                SELECT user_id, item_id, min(t) AS first_seen, max(t) AS last_seen,
                       countif(is_view)::INT AS views,
                       countif(is_save)::INT AS saved,
                       max(t) FILTER (is_save) AS last_save,
                       max(t) FILTER (is_contact) AS last_contact,
                       countif(is_view AND t >= {cut - DAY})::INT AS views_day,
                       greatest(countif(is_view AND t >= {cut - HOUR}) - 1, 0)
                           ::INT AS quick_returns,
                       max(t) FILTER (is_view) AS last_view,
                       max(next_t) FILTER (is_view) AS after_view
                FROM ordered
                GROUP BY user_id, item_id
            ), enriched AS MATERIALIZED (
                SELECT a.*, cat, reg, loc
                FROM actions a JOIN inventory USING (item_id)
            )
            SELECT qid, item_id, loc, first_seen, last_seen, views, saved,
                   (last_contact IS NOT NULL)::INT AS wrote,
                   last_save, last_contact, views_day, quick_returns,
                   row_number() OVER (
                       PARTITION BY qid ORDER BY last_seen DESC, item_id
                   )::INT AS recent_rank,
                   (nullif(least(
                       after_view,
                       CASE WHEN viewed > last_view AND viewed < {cut} THEN viewed END
                   ), {cut}) - last_view) / {MICROSECONDS_PER_SECOND} AS dwell_seconds
            FROM enriched JOIN selected USING (user_id, cat, reg)
            WHERE item_id <> anchor
        """

    def _summaries(self, folder: Path) -> None:
        """Считать каждое действие одним голосом при расчёте доли локации."""
        self.store.parquet(
            folder,
            "affinity",
            """
            WITH locations AS (
                SELECT qid, loc,
                       sum(views)::INT AS location_views,
                       sum(saved)::INT AS location_saves,
                       sum(wrote)::INT AS location_contacts,
                       sum(views + saved + wrote)::BIGINT AS interest
                FROM personal GROUP BY qid, loc
            )
            SELECT * EXCLUDE (interest),
                   interest / nullif(sum(interest) OVER (PARTITION BY qid), 0)
                       AS location_share
            FROM locations
            """,
        )
        self.store.parquet(
            folder,
            "context",
            """
            SELECT qid, count(*)::INT AS history_size,
                   sum(saved)::INT AS history_saves,
                   sum(wrote)::INT AS history_contacts,
                   sum(views_day)::INT AS history_day,
                   avg(wrote) AS user_contact_rate
            FROM personal GROUP BY qid
            """,
        )
