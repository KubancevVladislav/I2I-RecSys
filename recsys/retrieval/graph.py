"""Поиск объявлений по переходам покупателей между карточками.

Назначение:
    Объединить соседей опорного объявления и недавних объявлений покупателя.
Поддерживаемые форматы:
    Переходы, связи и результаты поиска в Parquet.
Зависимости:
    DuckDB для обработки событий, tqdm для отображения прогресса.
Примечания:
    Каждый покупатель даёт паре объявлений не более одного голоса.
"""

from pathlib import Path

from tqdm import tqdm

from ..config import DAY, HOUR
from ..data.storage import Store, file_info


class SessionGraph:
    """Ищет связанные объявления по нескольким источникам в истории покупателя.

    Args:
        store: Подключение DuckDB и хранилище расчётов текущего набора.

    Attributes:
        store: Доступ к настройкам, временным срезам и кэшу.
    """

    def __init__(self, store: Store) -> None:
        """Использовать то же подключение, на котором подготовлены запросы."""
        self.store = store

    def build(self, folder: Path, cut: int) -> None:
        """Создать представление graph с одной строкой на запрос и кандидата.

        Args:
            folder: Вариант кэша для выбранных запросов и настроек графа.
            cut: Момент прогноза в микросекундах относительно сбора данных.
        """
        self._transitions(cut)
        self._seeds(folder, cut)
        self._links(folder)
        self._rank(folder)

    def _transitions(self, cut: int) -> None:
        """Сохранить переходы в обоих направлениях для всех запросов среза.

        События одного покупателя всегда попадают в одну часть. Сортировка
        по исходному объявлению позволяет читать диапазоны ключей из Parquet
        при последующем поиске соседей.
        """
        config = self.store.config
        params = {
            "history": file_info(self.store.source / "history.parquet"),
            "days": config.lookback,
            "gap": config.gap,
            "partitions": config.partitions,
        }
        folder = self.store.variant(cut, "transitions", params)
        paths = []
        for part in tqdm(range(config.partitions), desc="Переходы", unit="часть"):
            query = f"""
                WITH ordered AS (
                    SELECT user_id, item_id, kind, t,
                           lag(item_id) OVER w AS prev_id,
                           lag(kind) OVER w AS prev_kind,
                           lag(t) OVER w AS prev_t
                    FROM recent
                    WHERE hash(user_id) % {config.partitions} = {part}
                    WINDOW w AS (
                        PARTITION BY user_id, cat ORDER BY t, item_id, kind
                    )
                ), adjacent AS MATERIALIZED (
                    SELECT user_id, prev_id, item_id, t - prev_t AS gap,
                           prev_kind = 'first_text_message' AS prev_message,
                           kind = 'first_text_message' AS is_message
                    FROM ordered
                    WHERE item_id <> prev_id AND t - prev_t <= {config.gap}
                )
                SELECT prev_id AS seed, item_id, user_id, gap, is_message AS wrote
                FROM adjacent
                UNION ALL
                SELECT item_id, prev_id, user_id, gap, prev_message
                FROM adjacent
                ORDER BY seed
            """
            path = self.store.parquet(folder, f"edges_{part}", query, quiet=True)
            paths.append(str(path))
        self.store.db.read_parquet(paths).create_view("transitions", replace=True)

    def _seeds(self, folder: Path, cut: int) -> None:
        """Назначить опоре позицию 0, остальным источникам позиции по давности.

        Вклад источника затухает с возрастом действия и его позицией в истории.
        Добавление в избранное и сообщение усиливают сигнал о предпочтениях.
        """
        query = f"""
            WITH sources AS (
                SELECT qid, anchor AS seed, 0 AS seed_rank, viewed AS last_seen,
                       1 AS interest
                FROM queries
                UNION ALL
                SELECT qid, item_id, recent_rank,
                       last_seen, 1 + (saved > 0)::INT + wrote::INT
                FROM personal
                JOIN queries USING (qid)
                WHERE item_id <> anchor
                  AND recent_rank <= {self.store.config.seed_items}
            )
            SELECT qid, anchor, cat, reg, seed, seed_rank,
                   sqrt(interest / (1 + seed_rank))
                     / sqrt(1 + ({cut} - last_seen) / {DAY}) AS seed_weight
            FROM sources
            JOIN queries USING (qid)
            ORDER BY seed
        """
        self.store.parquet(folder, "graph_seeds", query)

    def _links(self, folder: Path) -> None:
        """Считать каждую связь один раз для всех запросов с общим источником."""
        config = self.store.config
        size = config.anchor_batch * (1 + config.seed_items)
        ranges = self.store.db.sql(f"""
            WITH seeds AS (
                SELECT DISTINCT seed FROM graph_seeds
            ), numbered AS (
                SELECT seed, (row_number() OVER (ORDER BY seed) - 1) // {size} AS n
                FROM seeds
            )
            SELECT min(seed), max(seed) FROM numbered GROUP BY n ORDER BY n
        """).fetchall()
        paths = []
        for part, (low, high) in enumerate(
            tqdm(ranges or [(0, 0)], desc="Связи объявлений", unit="часть")
        ):
            query = self._link_query(low, high)
            path = self.store.parquet(folder, f"links_{part}", query, quiet=True)
            paths.append(str(path))
        self.store.db.read_parquet(paths).create_view("graph_links", replace=True)

    def _link_query(self, low: int, high: int) -> str:
        """Оценить соседей источника и перенести их вклад на запросы.

        Сообщение по соседнему объявлению добавляет вес голосу покупателя.
        Короткие переходы получают больший вес. Нормировка по активности
        кандидата снижает влияние часто просматриваемых объявлений.
        """
        config = self.store.config
        return f"""
            WITH sources AS MATERIALIZED (
                SELECT * FROM graph_seeds WHERE seed BETWEEN {low} AND {high}
            ), votes AS (
                SELECT seed, item_id, user_id,
                       min(gap) AS gap, bool_or(wrote) AS wrote
                FROM transitions
                SEMI JOIN sources USING (seed)
                WHERE seed BETWEEN {low} AND {high}
                GROUP BY seed, item_id, user_id
            ), pairs AS (
                SELECT seed, item_id, count(*)::INT AS shared,
                       countif(wrote)::INT AS paired_contacts,
                       min(gap) AS closest
                FROM votes
                GROUP BY seed, item_id
            ), scored AS MATERIALIZED (
                SELECT p.*, h.cat, h.reg, shared / sqrt(h.activity) AS similarity,
                       (shared + paired_contacts) / sqrt(h.activity)
                           / (1 + closest / {config.gap}) AS strength
                FROM pairs p
                JOIN hot h USING (item_id)
            ), neighbors AS MATERIALIZED (
                SELECT *
                FROM scored
                SEMI JOIN sources USING (seed, cat, reg)
                QUALIFY row_number() OVER (
                    PARTITION BY seed ORDER BY strength DESC, closest, item_id
                ) <= {config.neighbors}
            )
            SELECT qid, item_id, seed_rank, shared, paired_contacts, similarity,
                   closest / {HOUR} AS pair_gap, seed_weight * strength AS contribution
            FROM neighbors
            JOIN sources USING (seed, cat, reg)
            WHERE item_id <> anchor
            ORDER BY qid
        """

    def _rank(self, folder: Path) -> None:
        """Сложить голоса источников, сохранив отдельные признаки связи с опорой.

        Фиксированная точность слагаемых исключает зависимость суммы от порядка
        обработки потоками DuckDB. Ранее отправленные сообщения исключаются
        до ограничения числа кандидатов.
        """
        config = self.store.config
        total = self.store.db.sql("SELECT count(*) FROM queries").fetchone()[0]
        batches = range(0, max(1, total), config.anchor_batch)
        paths = []
        for start in tqdm(batches, desc="Соседи по переходам", unit="пакет"):
            end = start + config.anchor_batch
            query = f"""
                WITH combined AS (
                    SELECT qid, item_id,
                           sum(contribution::DECIMAL(18, 9))::DOUBLE AS graph_score,
                           count(*)::INT AS seed_count,
                           max(if(seed_rank = 0, shared, 0)) AS shared,
                           max(if(seed_rank = 0, paired_contacts, 0))
                               AS paired_contacts,
                           max(if(seed_rank = 0, similarity, 0)) AS similarity,
                           max(pair_gap) FILTER (seed_rank = 0) AS pair_gap,
                           min(seed_rank)::INT AS best_seed_rank
                    FROM graph_links
                    WHERE qid > {start} AND qid <= {end}
                    GROUP BY qid, item_id
                ), contacted AS (
                    SELECT qid, item_id FROM personal
                    WHERE qid > {start} AND qid <= {end} AND wrote = 1
                )
                SELECT *, row_number() OVER (
                    PARTITION BY qid
                    ORDER BY graph_score DESC, seed_count DESC, best_seed_rank, item_id
                )::INT AS graph_rank
                FROM combined
                ANTI JOIN contacted USING (qid, item_id)
                QUALIFY graph_rank <= {config.neighbors}
            """
            path = self.store.parquet(folder, f"graph_{start:07}", query, quiet=True)
            paths.append(str(path))
        self.store.db.read_parquet(paths).create_view("graph", replace=True)
