"""Схема настроек ноутбука и константы задачи.

Назначение:
    Зафиксировать единицы времени, календарь обучения и размеры выдачи.
    Значения параметров запуска задаются в блоках Config и Seed ноутбука.
"""

from dataclasses import dataclass
from pathlib import Path

HOUR = 3_600_000_000
DAY = 24 * HOUR
ANCHOR_WINDOW = 6 * HOUR
RETRIEVAL_DAYS = (10, 9, 8)
RANKING_DAYS = (7, 6, 5)
RERANK_DAYS = (4, 3)
VALID_CUT = -DAY
TEST_CUT = 0
TOP_K = 10
RETRIEVAL_K = 100
FILE_LIMIT = 5_000_000
INPUTS = ("catalog", "history", "requests")
MINUTE = HOUR // 60


@dataclass(frozen=True)
class Config:
    """Объединяет настройки, заданные в блоках Config и Seed ноутбука.

    Args:
        data, models, version: Корни данных, моделей и версия расчётов.
        threads, memory, batch, partitions, anchor_batch: Ресурсы и размеры пакетов.
        lookback, gap_minutes: Окно спроса в днях и пауза между событиями.
        neighbors, seed_items: Размер графа и число дополнительных опор.
        global_pool, local_pool: Лимиты по группе и локации.
        trend_pool, contact_pool: Лимиты по росту спроса и доле сообщений.
        session_pool, session_hours: Лимит соседей по сессиям и длительность окна.
        rerank_size: Число позиций для уточнения порядка.
        valid_split, seed: Доля пользователей на проверке и начальное состояние.
        rounds, learning_rate, leaves, min_leaf: Настройки деревьев.
        model_seeds: Настройки случайности LightGBM.
        extended: Включить расчёт по расширенным запросам.

    Attributes:
        gap: Пауза между событиями в единицах лога.
    """

    data: Path
    models: Path
    version: str
    threads: int
    memory: str
    batch: int
    partitions: int
    anchor_batch: int
    lookback: int
    gap_minutes: int
    neighbors: int
    seed_items: int
    global_pool: int
    local_pool: int
    trend_pool: int
    contact_pool: int
    session_pool: int
    session_hours: int
    rerank_size: int
    valid_split: int
    seed: int
    rounds: int
    learning_rate: float
    leaves: int
    min_leaf: int
    model_seeds: dict
    extended: bool

    @property
    def gap(self) -> int:
        """Перевести минуты в микросекунды."""
        return self.gap_minutes * MINUTE
