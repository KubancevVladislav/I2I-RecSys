"""Запуск обучения, валидации и пакетной выдачи.

Назначение:
    Связать этапы расчёта без ручной передачи путей и таблиц.
Поддерживаемые форматы:
    Исходные данные в Parquet и ответы в CSV.
Зависимости:
    DuckDB и LightGBM через модули проекта.
"""

from pathlib import Path
from time import perf_counter

from .config import TEST_CUT, VALID_CUT, Config
from .data.output import AnswerWriter
from .data.storage import Store, timed
from .evaluation import recommendation_properties, validate
from .ranking import Cascade
from .retrieval import CandidateGenerator


class Pipeline:
    """Управляет жизненным циклом одного запуска.

    Args:
        config: Параметры из ноутбука.

    Attributes:
        store: Таблицы выбранного набора.
        generator: Источники и признаки кандидатов.
        ranker: Три модели отбора и упорядочивания кандидатов.
        writer: Подготовка и контроль ответа.
        metrics: Локальные метрики, доступные после открытого запуска.
        properties: Новизна и покрытие основного ответа.

    Raises:
        FileNotFoundError: Отсутствуют исходные данные или модель.
    """

    def __init__(self, config: Config):
        self.store = Store(config)
        self.generator = CandidateGenerator(self.store)
        self.ranker = Cascade(self.store)
        self.writer = AnswerWriter(self.store)
        self.metrics = {}
        self.properties = {}

    def _fit_and_validate(self) -> None:
        with timed("Обучение каскада"):
            self.ranker.fit(self.generator)
        with timed("Проверка на последних сутках"):
            params, paths = self.generator.build(VALID_CUT)
            if not paths:
                raise ValueError("На проверочном срезе нет размеченных запросов")
            params = self.ranker.predict(VALID_CUT, params, paths)
            self.metrics = validate(self.store, params)

    def _answer(self, extra: bool = False) -> Path:
        params, paths = self.generator.build(TEST_CUT, extra)
        if paths:
            params = self.ranker.predict(TEST_CUT, params, paths)
        self.writer.prepare(params, extra, bool(paths))
        result = self.writer.export(extra)
        if not extra and paths:
            self.properties = recommendation_properties(self.store)
        return result

    def run(self) -> Path:
        """Получить основной ответ до запуска дополнительного расчёта."""
        start = perf_counter()
        source = self.store.source
        print(f"Набор данных {source.name}")
        with self.store.db:
            if source.name == "public_dataset":
                self._fit_and_validate()
            else:
                self.ranker.load()
            with timed("Основная выдача"):
                result = self._answer()
            print(f"До основного ответа {perf_counter() - start:.1f} с")
            if self.store.config.extended:
                if (source / "requests_extra.parquet").is_file():
                    with timed("Расширенная выдача"):
                        self._answer(extra=True)
                else:
                    print("Нет requests_extra.parquet. Основной ответ сохранён.")
        print(f"Общее время {perf_counter() - start:.1f} с")
        return result
