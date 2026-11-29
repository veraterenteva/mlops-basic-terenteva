"""Тесты стадии generate: создание синтетического набора данных.

Первая стадия пайплайна пишет ``data/raw.csv`` по известному линейному закону
``y = 2.5*f0 - 1.5*f1 + 0.75*f2 + шум``. Коэффициенты известны, поэтому
качество модели можно проверять не только по агрегированной метрике, но и
сравнением с истиной.
"""

import csv
import random

import pytest

from mlops.config import DEFAULT_PARAMS, Params
from mlops.generate import (
    TRUE_WEIGHTS,
    build_row,
    generate_dataset,
    generate_rows,
    write_csv,
)


@pytest.mark.unit
def test_build_row_appends_target() -> None:
    # Признаки копируются как есть, цель считается из них.
    row = build_row([1.0, 2.0, 3.0], TRUE_WEIGHTS, noise=0.0, rng=random.Random(0))
    expected = sum(w * v for w, v in zip(TRUE_WEIGHTS, [1.0, 2.0, 3.0], strict=True))
    # Без шума цель в точности равна взвешенной сумме.
    assert row[:3] == [1.0, 2.0, 3.0]
    assert row[3] == pytest.approx(expected)


@pytest.mark.unit
def test_generate_rows_is_deterministic(params: Params) -> None:
    # Один seed обязан давать побайтово одинаковые строки, иначе DVC считал бы
    # стадию изменившейся при каждом запуске.
    assert generate_rows(params) == generate_rows(params)


@pytest.mark.unit
def test_generate_rows_respects_sample_count(params: Params) -> None:
    # n_samples строк, в каждой n_features значений плюс цель.
    rows = generate_rows(params)
    assert len(rows) == params["n_samples"]
    assert all(len(row) == params["n_features"] + 1 for row in rows)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("n_samples", "message"),
    [
        # Пустой набор данных бессмыслен.
        (0, "must be positive"),
        # Отрицательное число строк не имеет смысла.
        (-5, "must be positive"),
    ],
)
def test_generate_rows_rejects_bad_sample_count(
    params: Params, n_samples: int, message: str
) -> None:
    # Оба граничных значения падают с одинаковым понятным текстом.
    broken: Params = {**params, "n_samples": n_samples}
    with pytest.raises(ValueError, match=message):
        generate_rows(broken)


@pytest.mark.unit
def test_generate_rows_rejects_negative_noise(params: Params) -> None:
    # Отрицательная сигма не имеет смысла для нормального распределения.
    broken: Params = {**params, "noise": -1.0}
    with pytest.raises(ValueError, match="non-negative"):
        generate_rows(broken)


@pytest.mark.unit
def test_generate_rows_rejects_unknown_feature_count(params: Params) -> None:
    # Истинных коэффициентов ровно три, поэтому другое число признаков не
    # отображается на них.
    broken: Params = {**params, "n_features": 5}
    with pytest.raises(ValueError, match="n_features must be"):
        generate_rows(broken)


@pytest.mark.unit
def test_write_csv_creates_header(tmp_path) -> None:
    # Путь внутри вложенной папки доказывает, что родительские папки создаются.
    path = tmp_path / "nested" / "out.csv"
    write_csv(path, [[1.0, 2.0, 3.0]], n_features=2)
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["f0", "f1", "target"]
    assert rows[1] == ["1.0", "2.0", "3.0"]


@pytest.mark.unit
def test_write_csv_rejects_empty_rows(tmp_path) -> None:
    # Файл, который выглядит корректным, но не содержит данных, создавать
    # нельзя.
    with pytest.raises(ValueError, match="must not be empty"):
        write_csv(tmp_path / "out.csv", [], n_features=1)


@pytest.mark.integration
def test_generate_dataset_writes_file(tmp_path) -> None:
    path = generate_dataset(DEFAULT_PARAMS, tmp_path / "raw.csv")
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    # Одна строка заголовка плюс по строке на каждый образец.
    assert len(lines) == DEFAULT_PARAMS["n_samples"] + 1
