"""Происхождение данных: короткий паспорт файла, по которому запуск можно
понять спустя месяцы.

DVC и так хранит md5 каждого выхода в ``dvc.lock``. Этот хеш хорош для
отслеживания изменений и отвечает на вопрос «те же ли это байты», но человеку
в интерфейсе MLflow тридцать два символа ничего не говорят. Строка «200 строк,
3 признака» сразу показывает, что запуск был настоящим, а не дымовым тестом.
Поэтому ``data/dataset.json`` записывает обе половины: хеш для инструментов и
форму для людей. Файл объявлен выходом стадии prepare и хранится вместе с
данными, которые описывает.

Torch и MLflow здесь не импортируются: это обычная работа с файлами, которая
не должна тянуть за собой стек обучения.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from mlops.config import Paths
from mlops.data import load_csv

#: Размер порции при чтении файла: мегабайта хватает, чтобы не делать тысячи
#: системных вызовов на большой CSV.
_CHUNK_SIZE = 1024 * 1024


def md5_of_file(path: Path) -> str:
    """Возвращает md5-хеш содержимого файла.

    Это тот же хеш, что даёт ``hashlib.md5(path.read_bytes())``, но файл
    читается кусками и целиком в память не загружается.
    """
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path, name: str = "raw") -> dict[str, Any]:
    """Описывает CSV: имя, хеш, число строк и число признаков.

    ``name`` — короткая метка, из которой собираются имена тегов MLflow
    (``dataset.<name>.md5``); она же позволит описать второй файл данных, если
    он появится в пайплайне.
    """
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")

    dataset = load_csv(path)
    return {
        "name": name,
        "md5": md5_of_file(path),
        "n_rows": len(dataset),
        "n_features": dataset.n_features,
    }


def dataset_fingerprint(paths: Paths) -> dict[str, Any]:
    """Описывает исходный набор данных пайплайна ``data/raw.csv``."""
    return file_fingerprint(paths.raw, name="raw")


def write_fingerprint(path: Path, fingerprint: dict[str, Any]) -> Path:
    """Записывает паспорт набора данных в JSON и возвращает путь."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    return path


def load_fingerprint(path: Path) -> dict[str, Any]:
    """Читает паспорт, записанный :func:`write_fingerprint`."""
    if not path.exists():
        raise FileNotFoundError(f"dataset fingerprint not found: {path}")
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("dataset fingerprint must be a JSON object")
    return dict(payload)
