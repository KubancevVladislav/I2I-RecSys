"""Подготовка и проверка файлов рекомендаций.

Назначение:
    Дополнить короткие списки из каталога, проверить выдачу и записать ответ.
Поддерживаемые форматы:
    Запросы и промежуточные таблицы в Parquet, ответы в CSV в кодировке UTF-8.
Зависимости:
    DuckDB через хранилище проекта.
"""

from pathlib import Path

from ..config import FILE_LIMIT, TEST_CUT, TOP_K
from .storage import Store, path_sql, timed


class AnswerWriter:
    """Собирает основной и расширенный ответы в порядке убывания релевантности.

    Args:
        store: Хранилище с запросами, каталогом, исключениями и результатом модели.

    Attributes:
        store: Хранилище текущего набора данных.

    Raises:
        ValueError: Нарушены правила выдачи или формат ответа.
    """

    def __init__(self, store: Store):
        self.store = store

    def prepare(self, params: dict, extra: bool, has_queries: bool) -> None:
        """Подготовить строки основных запросов или дополнение к ним.

        В расширенном режиме основная выдача уже сохранена в main_rows.
        Для неизвестной опоры нет подтверждённой группы, поэтому список пуст.
        """
        name = "additional" if extra else "main_rows"
        if not has_queries:
            self.store.db.execute(f"""
                CREATE OR REPLACE TEMP VIEW {name} AS
                SELECT request_id, NULL::VARCHAR AS item_ids FROM queries
            """)
            return

        folder = self.store.variant(
            TEST_CUT, "output", dict(params, k=TOP_K, extra=extra)
        )
        self._complete_lists(folder)
        with timed("Проверка объявлений"):
            self._check_lists()
        self.store.parquet(
            folder,
            name,
            """
            SELECT request_id,
                   string_agg(item_id::VARCHAR, ' ' ORDER BY pos) AS item_ids
            FROM queries LEFT JOIN completed USING (qid)
            GROUP BY request_id
        """,
        )

    def _complete_lists(self, folder: Path) -> None:
        """После модельных позиций добавить резерв с приоритетом той же локации."""
        self.store.parquet(
            folder,
            "completed",
            f"""
            WITH short AS (
                SELECT qid, count(pos) AS n
                FROM queries LEFT JOIN reranking USING (qid)
                GROUP BY qid HAVING n < {TOP_K}
            ), reserve AS (
                SELECT qid, item_id, n + row_number() OVER (
                    PARTITION BY qid ORDER BY (home = loc) DESC NULLS LAST, item_id
                ) AS pos
                FROM short JOIN queries USING (qid)
                JOIN inventory USING (cat, reg)
                ANTI JOIN blocked USING (user_id, item_id)
                ANTI JOIN reranking USING (qid, item_id)
                WHERE item_id <> anchor
                QUALIFY pos <= {TOP_K}
            )
            SELECT qid, item_id, pos FROM reranking
            UNION ALL FROM reserve
        """,
        )

    def _check_lists(self) -> None:
        """Проверить допуск, позиции и отсутствие резерва для коротких списков."""
        invalid = self.store.db.sql(f"""
            SELECT qid FROM completed c
            JOIN queries q USING (qid)
            LEFT JOIN inventory i USING (item_id)
            LEFT JOIN blocked b USING (user_id, item_id)
            GROUP BY qid
            HAVING count(*) > {TOP_K} OR count(DISTINCT c.item_id) <> count(*)
                OR min(pos) <> 1 OR max(pos) <> count(*)
                OR count(DISTINCT pos) <> count(*) OR count(b.item_id) > 0
                OR bool_or(i.item_id IS NULL OR c.item_id = anchor
                           OR i.cat IS DISTINCT FROM q.cat
                           OR i.reg IS DISTINCT FROM q.reg)
            LIMIT 1
        """).fetchone()
        if invalid:
            raise ValueError(f"Недопустимая выдача для qid={invalid[0]}")

        missing = self.store.db.sql(f"""
            WITH short AS (
                SELECT qid FROM queries LEFT JOIN completed USING (qid)
                GROUP BY qid HAVING count(pos) < {TOP_K}
            )
            SELECT qid FROM short JOIN queries USING (qid)
            JOIN inventory USING (cat, reg)
            ANTI JOIN blocked USING (user_id, item_id)
            ANTI JOIN completed USING (qid, item_id)
            WHERE item_id <> anchor LIMIT 1
        """).fetchone()
        if missing:
            raise ValueError(f"В выдаче qid={missing[0]} есть свободные позиции")

    def export(self, extra: bool = False) -> Path:
        """Заменить предыдущий ответ только после проверки нового CSV."""
        folder = self.store.config.data / "outputs" / self.store.source.name
        folder.mkdir(parents=True, exist_ok=True)
        suffix = "_extra" if extra else ""
        target = folder / f"answer{suffix}.csv"
        temp = target.with_suffix(".part")
        inputs = self.store.source / f"requests{suffix}.parquet"
        rows = "FROM main_rows"
        if extra:
            rows += " UNION ALL FROM additional"
        self.store.db.execute(f"""
            COPY (SELECT * FROM ({rows}) ORDER BY request_id)
            TO {path_sql(temp)} (FORMAT CSV, HEADER TRUE)
        """)
        if not extra and temp.stat().st_size > FILE_LIMIT:
            raise ValueError("Основной файл превышает 5 МБ")
        total, short, empty = self._check_csv(temp, inputs, rows)
        temp.replace(target)
        print(f"Запросов {total:,}, неполных списков {short:,}, пустых {empty:,}")
        print(f"{target.resolve()} ({target.stat().st_size:,} байт)")
        if not extra:
            self._compare_reference(target)
        return target

    def _compare_reference(self, answer: Path) -> None:
        """Сравнить основной ответ с отдельной копией отправленного файла."""
        reference = self.store.config.data / "reference" / self.store.source.name
        expected = reference / "answer.csv"
        if not expected.is_file():
            return
        if expected.read_bytes() != answer.read_bytes():
            raise ValueError(f"Ответ сохранён, но отличается от {expected}")
        print(f"Побайтовое совпадение подтверждено | {expected}")

    def _check_csv(self, path: Path, inputs: Path, rows: str) -> tuple[int, int, int]:
        """Сверить записанные строки с исходными запросами и порядком позиций."""
        with path.open(encoding="utf-8") as file:
            if file.readline().rstrip("\r\n") != "request_id,item_ids":
                raise ValueError("Неверный заголовок CSV")
        db = self.store.db
        db.read_csv(
            str(path),
            header=True,
            columns={"request_id": "VARCHAR", "item_ids": "VARCHAR"},
            auto_detect=False,
            delimiter=",",
        ).create_view("written", replace=True)
        total, unique, errors, short, empty = db.sql(f"""
            SELECT count(*), count(DISTINCT w.request_id),
                   countif(w.request_id IS NULL OR expected.request_id IS NULL
                           OR src.request_id IS NULL
                           OR w.item_ids IS DISTINCT FROM expected.item_ids),
                   count(*) FILTER (len(string_split(w.item_ids, ' ')) < {TOP_K}),
                   count(*) FILTER (w.item_ids IS NULL)
            FROM written w FULL JOIN ({rows}) expected USING (request_id)
            FULL JOIN {path_sql(inputs)} src USING (request_id)
        """).fetchone()
        db.execute("DROP VIEW written")
        if total != unique or errors:
            raise ValueError("Файл не совпадает с запросами или рассчитанной выдачей")
        return total, short, empty
