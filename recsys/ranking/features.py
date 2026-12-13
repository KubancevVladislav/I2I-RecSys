"""Состав признаков моделей и признаки списка кандидатов.

Назначение:
    Зафиксировать порядок входных столбцов и описать, как после отбора
    вычисляются признаки для последнего этапа.
Поддерживаемые форматы:
    Пакеты кандидатов в Parquet.
Зависимости:
    NumPy и DuckDB.
"""

from pathlib import Path

import numpy as np

from ..data.storage import path_sql

RETRIEVE = "retrieval"
RANK = "ranking"
REFINE = "reranking"

SIGNALS = """
    activity daily fresh likes contacts popularity like_rate contact_rate
    idle_hours observed_hours recent_share hourly fresh_likes fresh_contacts
    positive_age activity_per_hour trend_score conversion_score
    views saved views_day seen_age relative_time save_age span_hours
    dwell_seconds recent_rank quick_returns same_location anchor_age
    graph_score graph_rank seed_count shared paired_contacts similarity
    pair_gap best_seed_rank session_score session_rank profile_score profile_rank
    global_rank local_rank trend_rank conversion_rank
    location_views location_saves location_contacts location_share
    history_size history_saves history_contacts history_day user_contact_rate
    view_share source_count
""".split()
SHORTLIST = (
    SIGNALS
    + """
    retrieval_score retrieval_rank retrieval_gap interest_count strongest_peer
    local_frequency top_location same_interest
""".split()
)
CONTEXT = (
    SHORTLIST
    + """
    ranking_score ranking_rank ranking_gap disagreement top_geo_share
    list_seen list_saved list_consensus peer_ratio
""".split()
)
FEATURES = {RETRIEVE: SIGNALS, RANK: SIGNALS, REFINE: CONTEXT}


def matrix(rows: dict, names: list[str]) -> np.ndarray:
    """Сохранить пропуски как NaN и фиксировать порядок столбцов модели."""
    result = np.empty((len(rows["qid"]), len(names)), dtype=np.float32)
    for index, name in enumerate(names):
        column = np.ma.asarray(rows[name], dtype=np.float32)
        result[:, index] = column.filled(np.nan)
    return result


def context_sql(stage: str, path: Path) -> str:
    """Измерить положение кандидата относительно конкурентов того же запроса."""
    if stage == REFINE:
        return "SELECT qid, item_id, score, pos FROM predictions"
    if stage == RETRIEVE:
        columns = """
            score AS retrieval_score, pos AS retrieval_rank,
            max(score) OVER w - score AS retrieval_gap,
            count(recent_rank) OVER w AS interest_count,
            max(session_score) OVER w AS strongest_peer,
            count(*) OVER (PARTITION BY qid, loc) AS local_frequency,
            (loc = first_value(loc) OVER (
                PARTITION BY qid ORDER BY pos
            ))::INT AS top_location,
            count(*) OVER (PARTITION BY qid, saved > 0) AS same_interest
        """
    else:
        columns = """
            score AS ranking_score, pos AS ranking_rank,
            max(score) OVER w - score AS ranking_gap,
            retrieval_rank - pos AS disagreement,
            count(*) OVER (PARTITION BY qid, loc) / count(*) OVER w
                AS top_geo_share,
            count(recent_rank) OVER w AS list_seen,
            countif(saved > 0) OVER w AS list_saved,
            countif(source_count > 1) OVER w AS list_consensus,
            session_score / nullif(max(session_score) OVER w, 0) AS peer_ratio
        """
    return f"""
        SELECT p.*, {columns}
        FROM {path_sql(path)} p JOIN predictions USING (qid, item_id)
        WINDOW w AS (PARTITION BY qid)
    """
