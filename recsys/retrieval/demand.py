"""Оценка спроса на объявления перед формированием рекомендаций.

Назначение:
    Подготовить признаки объявления и списки кандидатов по популярности,
    темпу набора интереса и склонности покупателей к первому сообщению.
Поддерживаемые форматы:
    Таблицы признаков и позиций объявлений в Parquet.
Зависимости:
    DuckDB через хранилище проекта.
Примечания:
    Время первого наблюдения в окне истории может отличаться от даты публикации.
"""

from pathlib import Path

from ..config import ANCHOR_WINDOW, HOUR
from ..data.storage import Store

CONTACT_WEIGHT = 2
PRIOR_EVENTS = 20


class Demand:
    """Рассчитывает интерес покупателей к объявлениям на заданном срезе.

    Args:
        store: Хранилище с таблицами hot и recent текущего среза.

    Attributes:
        store: Доступ к DuckDB, кэшу и размерам списков кандидатов.
    """

    def __init__(self, store: Store) -> None:
        """Использовать то же подключение, на котором подготовлен срез."""
        self.store = store

    def build(self, folder: Path, cut: int) -> None:
        """Открыть признаки demand и объединённый список popular.

        Args:
            folder: Каталог варианта расчёта с учётом всех лимитов отбора.
            cut: Правая, исключённая граница истории в микросекундах.
        """
        self.store.parquet(folder, "demand", self._features(cut))
        self.store.parquet(folder, "popular", self._pools())

    @staticmethod
    def _features(cut: int) -> str:
        """Учитывать события последнего окна дважды в оценке конверсии.

        Для сглаживания добавляется PRIOR_EVENTS условных событий со
        средней по срезу долей сообщений. Чем дольше нет активности, тем
        меньше вес этой оценки. Для тренда первое сообщение получает
        двойной вес по сравнению с добавлением в избранное.
        """
        hour_start = cut - HOUR
        fresh_start = cut - ANCHOR_WINDOW
        return f"""
            WITH actions AS (
                SELECT item_id,
                       countif(t >= {hour_start})::INT AS hourly,
                       countif(t >= {fresh_start} AND kind = 'favorite')::INT
                           AS fresh_likes,
                       countif(t >= {fresh_start} AND kind = 'first_text_message')::INT
                           AS fresh_contacts,
                       max(t) FILTER (kind IN ('favorite', 'first_text_message'))
                           AS last_positive
                FROM recent
                WHERE t < {cut} AND (
                    t >= {hour_start} OR kind IN ('favorite', 'first_text_message')
                )
                GROUP BY item_id
            ), prior AS (
                SELECT sum(contacts) / sum(activity) AS base_rate
                FROM hot
            ), features AS (
                SELECT item_id, cat, reg, loc, activity, daily, fresh,
                       likes, contacts, popularity,
                       likes / activity AS like_rate,
                       contacts / activity AS contact_rate,
                       ({cut} - last_time) / {HOUR} AS idle_hours,
                       ({cut} - first_time) / {HOUR} AS observed_hours,
                       fresh / activity AS recent_share,
                       coalesce(hourly, 0) AS hourly,
                       coalesce(fresh_likes, 0) AS fresh_likes,
                       coalesce(fresh_contacts, 0) AS fresh_contacts,
                       ({cut} - last_positive) / {HOUR} AS positive_age
                FROM hot LEFT JOIN actions USING (item_id)
            )
            SELECT features.*,
                   activity / (observed_hours + 1) AS activity_per_hour,
                   ({CONTACT_WEIGHT} * contacts + likes + fresh + 1)
                       / sqrt(observed_hours + 1) AS trend_score,
                   (contacts + fresh_contacts + {PRIOR_EVENTS} * base_rate)
                       / (activity + fresh + {PRIOR_EVENTS})
                       / sqrt(1 + idle_hours / {ANCHOR_WINDOW / HOUR})
                       AS conversion_score
            FROM features CROSS JOIN prior
        """

    def _pools(self) -> str:
        """Сохранить все четыре позиции для каждого отобранного объявления.

        Для сортировки достаточно ключей и трёх оценок. Ограничения на
        позиции применяются после ранжирования всей группы.
        """
        config = self.store.config
        return f"""
            SELECT cat, reg, loc, item_id,
                   row_number() OVER (
                       PARTITION BY cat, reg ORDER BY popularity DESC, item_id
                   )::INT AS global_rank,
                   row_number() OVER (
                       PARTITION BY cat, reg, loc ORDER BY popularity DESC, item_id
                   )::INT AS local_rank,
                   row_number() OVER (
                       PARTITION BY cat, reg ORDER BY trend_score DESC, item_id
                   )::INT AS trend_rank,
                   row_number() OVER (
                       PARTITION BY cat, reg ORDER BY conversion_score DESC, item_id
                   )::INT AS conversion_rank
            FROM demand
            QUALIFY global_rank <= {config.global_pool}
                 OR local_rank <= {config.local_pool}
                 OR trend_rank <= {config.trend_pool}
                 OR conversion_rank <= {config.contact_pool}
        """
