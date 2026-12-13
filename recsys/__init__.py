"""Рекомендации к объявлениям Avito.

Назначение:
    Предоставить ноутбуку настройки и точку запуска пайплайна.
Зависимости:
    DuckDB, NumPy, SciPy, LightGBM и tqdm.
"""

from .config import Config
from .pipeline import Pipeline

__all__ = ["Config", "Pipeline"]
