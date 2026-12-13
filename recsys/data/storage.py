"""Доступ к исходным данным и сохранённым результатам.

Назначение:
    Открыть один набор данных и переиспользовать совместимые расчёты.
Поддерживаемые форматы:
    Parquet для таблиц и JSON для параметров этапа.
Зависимости:
    DuckDB.
"""

import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import duckdb

from ..config import INPUTS, Config


def dataset_path(data: Path) -> Path:
    """При наличии индивидуального набора исключить переход на пример."""
    private = data / "private_dataset"
    source = data / "public_dataset"
    if private.exists() and any(private.iterdir()):
        source = private
    missing = [
        f"{name}.parquet"
        for name in INPUTS
        if not (source / f"{name}.parquet").is_file()
    ]
    if missing:
        raise FileNotFoundError(f"В {source} не хватает файлов {', '.join(missing)}")
    return source


def file_info(path: Path) -> list:
    """Получить признаки изменения исходного файла без чтения содержимого."""
    stat = path.stat()
    return [path.name, stat.st_size, stat.st_mtime_ns]


@contextmanager
def timed(label):
    """Показать начало и время выполнения этапа."""
    start = perf_counter()
    print(f"{label} ...", flush=True)
    yield
    print(f"{label} готово за {perf_counter() - start:.1f} с", flush=True)


def path_sql(path):
    """Защитить кавычки в пути к локальному файлу для SQL."""
    return "'" + path.as_posix().replace("'", "''") + "'"


class Store:
    """Открывает таблицы DuckDB и сохраняет результаты этапов.

    Args:
        config: Настройки запуска из ноутбука.

    Attributes:
        config: Параметры расчёта.
        source: Папка выбранного набора.
        db: Подключение DuckDB на время одного запуска.

    Raises:
        FileNotFoundError: Отсутствует обязательная таблица.
    """

    def __init__(self, config: Config):
        self.config = config
        self.source = dataset_path(config.data)
        self.db = duckdb.connect(
            config={
                "threads": config.threads,
                "memory_limit": config.memory,
                "preserve_insertion_order": False,
                "temp_directory": str(config.data / "processed" / "tmp"),
            }
        )
        for name in INPUTS:
            path = self.source / f"{name}.parquet"
            self.db.read_parquet(str(path)).create_view(name)

    def variant(self, cut: int | str, stage: str, params: dict) -> Path:
        """Найти вариант этапа по метаданным или создать новую папку."""
        root = self.config.data / "processed"
        if stage == "ranker":
            root = self.config.models
        base = root / self.source.name / self.config.version / str(cut) / stage
        for manifest in sorted(base.glob("*/params.json")):
            if json.loads(manifest.read_text(encoding="utf-8")) == params:
                return manifest.parent
        index = len(list(base.glob("*"))) + 1
        folder = base / f"run{index:03}"
        folder.mkdir(parents=True)
        (folder / "params.json").write_text(
            json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return folder

    def parquet(self, folder: Path, name: str, query: str, quiet: bool = False) -> Path:
        """Зарегистрировать таблицу после полной записи или взять её из кэша."""
        path = folder / f"{name}.parquet"
        if not path.exists():
            temp = path.with_suffix(".part")
            with nullcontext() if quiet else timed(name):
                self.db.execute(f"COPY ({query}) TO {path_sql(temp)} (FORMAT PARQUET)")
                temp.replace(path)
        self.db.read_parquet(str(path)).create_view(name, replace=True)
        return path
