"""Генерация синтетических данных.

Генератор пишет детерминированный CSV: один и тот же ``seed`` всегда даёт одни
и те же строки, на этом и держится воспроизводимость стадий DVC.
"""

import csv
import random
from pathlib import Path

from mlops.config import Params

# Истинные коэффициенты зафиксированы, чтобы обученную модель можно было
# сравнить с известным ответом, а не только с агрегированной метрикой.
TRUE_WEIGHTS = (2.5, -1.5, 0.75)


def build_row(
    features: list[float],
    weights: tuple[float, ...],
    noise: float,
    rng: random.Random,
) -> list[float]:
    """Возвращает вектор признаков с дописанным целевым значением."""
    signal = sum(
        weight * value for weight, value in zip(weights, features, strict=True)
    )
    target = signal + rng.gauss(0.0, noise)
    return [*features, target]


def generate_rows(params: Params) -> list[list[float]]:
    """Создаёт ``n_samples`` строк из ``n_features`` признаков и цели."""
    n_features = params["n_features"]
    if n_features != len(TRUE_WEIGHTS):
        raise ValueError(f"n_features must be {len(TRUE_WEIGHTS)}")
    if params["n_samples"] <= 0:
        raise ValueError("n_samples must be positive")
    if params["noise"] < 0:
        raise ValueError("noise must be non-negative")

    rng = random.Random(params["seed"])
    rows: list[list[float]] = []
    for _ in range(params["n_samples"]):
        features = [rng.uniform(-5.0, 5.0) for _ in range(n_features)]
        rows.append(build_row(features, TRUE_WEIGHTS, params["noise"], rng))
    return rows


def write_csv(path: Path, rows: list[list[float]], n_features: int) -> None:
    """Записывает строки в CSV вместе с заголовком."""
    if not rows:
        raise ValueError("rows must not be empty")

    path.parent.mkdir(parents=True, exist_ok=True)
    header = [f"f{index}" for index in range(n_features)] + ["target"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def generate_dataset(params: Params, output: Path) -> Path:
    """Создаёт сырой набор данных и возвращает путь к нему."""
    rows = generate_rows(params)
    write_csv(output, rows, params["n_features"])
    return output
