"""Оценка ранжирования и свойств готовой выдачи.

Назначение:
    Измерить качество на историческом срезе, новизну и покрытие ответа.
Поддерживаемые форматы:
    Таблица попаданий в Parquet.
Зависимости:
    DuckDB и NumPy.
"""

import numpy as np

from .config import ANCHOR_WINDOW, HOUR, TOP_K, VALID_CUT
from .data.storage import Store


def _report_history_segments(store: Store) -> None:
    """Сравнить полноту поиска по целевым парам с историей и без неё.

    Доля внутри сегмента рассчитывается по всем целевым парам сразу.
    Для основного Recall@100 сначала вычисляется доля по каждому запросу.
    """
    rows = store.db.sql("""
        SELECT p.item_id IS NOT NULL AS known, count(*) AS targets,
               count(h.retrieval_rank) AS found, count(h.pos) AS shown
        FROM hits h LEFT JOIN personal p USING (qid, item_id)
        GROUP BY known ORDER BY known DESC
    """).fetchall()
    print("Целевые пары запрос-объявление по истории до среза")
    for known, targets, found, shown in rows:
        segment = "Были действия" if known else "Не было действий"
        print(
            f"{segment} | целей {targets:,} | в топ-100 {found:,} "
            f"({found / targets:.1%}) | в топ-10 {shown:,} ({shown / targets:.1%})"
        )


def validate(store: Store, params: dict) -> dict:
    """Сравнить этапы на запросах с непустым множеством целей.

    Каждая цель сохраняется в hits, даже если в выдаче её нет. Теоретический
    максимум NDCG@10 для первой сотни получается при расположении всех
    найденных целей в начале списка. Знаменатель учитывает и пропущенные цели.
    """
    db = store.db
    folder = store.variant(VALID_CUT, "validation", params)
    store.parquet(
        folder,
        "hits",
        """
        SELECT q.qid, l.item_id, c.retrieval_rank, r.ranking_rank, f.pos
        FROM queries q JOIN labels l USING (request_id)
        LEFT JOIN retrieval c USING (qid, item_id)
        LEFT JOIN ranking r USING (qid, item_id)
        LEFT JOIN reranking f USING (qid, item_id)
    """,
    )
    results = db.sql(f"""
        SELECT qid, count(*) AS relevant,
               count(retrieval_rank) AS found,
               count(pos) AS shown,
               sum(if(retrieval_rank <= {TOP_K}, 1 / log2(1 + retrieval_rank), 0))
                   AS retrieval_dcg,
               sum(if(ranking_rank <= {TOP_K}, 1 / log2(1 + ranking_rank), 0))
                   AS ranking_dcg,
               sum(if(pos <= {TOP_K}, 1 / log2(1 + pos), 0)) AS dcg
        FROM hits GROUP BY qid ORDER BY qid
    """).fetchnumpy()
    weights = 1 / np.log2(np.arange(1, TOP_K + 1) + 1)
    ideal_dcg = np.r_[0.0, np.cumsum(weights)]
    relevant = results["relevant"]
    found = results["found"]
    shown = results["shown"]
    ideal = ideal_dcg[np.minimum(relevant, TOP_K)]
    total = db.sql("SELECT count(*) FROM anchors").fetchone()[0]
    buyers = db.sql("SELECT count(DISTINCT user_id) FROM queries").fetchone()[0]
    hours = ANCHOR_WINDOW // HOUR
    print(f"Исторические запросы за {hours} ч | всего {total:,}")
    print(f"Без целевых сообщений за следующие сутки | {total - len(ideal):,}")
    print(f"В оценке | запросов {len(ideal):,} | покупателей {buyers:,}")
    print(f"Целевых пар запрос-объявление | {relevant.sum():,}")
    if not len(ideal):
        raise ValueError("На срезе нет размеченных запросов")

    metrics = {
        "Recall@100": (found / relevant).mean(),
        "NDCG@10 retrieval": (results["retrieval_dcg"] / ideal).mean(),
        "NDCG@10 ranking": (results["ranking_dcg"] / ideal).mean(),
        "NDCG@10 reranking": (results["dcg"] / ideal).mean(),
        "HitRate@100": (found > 0).mean(),
        "HitRate@10": (shown > 0).mean(),
        "Recall@10": (shown / relevant).mean(),
        "Макс. NDCG@10 из топ-100": (
            ideal_dcg[np.minimum(found, TOP_K)] / ideal
        ).mean(),
    }
    for name, value in metrics.items():
        print(f"{name:<25} {value:.6f}")
    _report_history_segments(store)
    return metrics


def _eligible_catalog_size(store: Store) -> int:
    """Посчитать объявления, допустимые хотя бы для одного запроса.

    В каждой паре микрокатегории и региона из размера каталога вычитаются
    объявления, исключённые у всех запросов группы. Достаточно хранить
    только исключения. Опора с прошлым сообщением считается один раз.
    """
    return store.db.sql("""
        WITH requested AS (
            SELECT cat, reg, count(*) AS requests_in_group
            FROM queries GROUP BY cat, reg
        ), excluded AS (
            SELECT qid, anchor AS item_id, cat, reg FROM queries
            UNION
            SELECT qid, item_id, cat, reg
            FROM queries JOIN blocked USING (user_id)
        ), unavailable AS (
            SELECT item_id, cat, reg
            FROM excluded JOIN requested USING (cat, reg)
            GROUP BY item_id, cat, reg, requests_in_group
            HAVING count(*) = requests_in_group
        )
        SELECT count(*) FROM inventory
        SEMI JOIN requested USING (cat, reg)
        ANTI JOIN unavailable USING (item_id, cat, reg)
    """).fetchone()[0]


def recommendation_properties(store: Store) -> dict:
    """Измерить новизну и покрытие основной выдачи после добора.

    В personal есть все прошлые взаимодействия покупателя с допустимыми
    объявлениями его группы. Отсутствие такой пары означает новизну
    в пределах доступного лога. Пустые позиции в расчёт не входят.
    """
    positions, novel, items, served = store.db.sql("""
        SELECT count(*), countif(p.item_id IS NULL),
               count(DISTINCT c.item_id), count(DISTINCT c.qid)
        FROM completed c LEFT JOIN personal p USING (qid, item_id)
    """).fetchone()
    requests = store.db.sql("SELECT count(*) FROM queries").fetchone()[0]
    eligible = _eligible_catalog_size(store)
    counts = {
        "Novelty@10": (novel, positions),
        "Catalog Coverage@10": (items, eligible),
        "Request Coverage@10": (served, requests),
    }
    result = {}
    print("Свойства основного ответа после добора из каталога")
    for name, (numerator, denominator) in counts.items():
        value = numerator / denominator if denominator else None
        result[name] = value
        if value is None:
            print(f"{name} | нет данных для расчёта")
        else:
            print(f"{name} | {numerator:,} из {denominator:,} ({value:.2%})")
    return result
