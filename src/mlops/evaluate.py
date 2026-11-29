"""Стадия оценки: считает метрики обученной модели на тестовой части."""

import csv
import json
from pathlib import Path

from mlops.data import load_csv
from mlops.metrics import all_metrics
from mlops.model import load_model, predict

#: Порядок колонок в ``predictions.csv``.
PREDICTION_COLUMNS = ("actual", "predicted", "residual")


def write_predictions(path: Path, actual: list[float], predicted: list[float]) -> Path:
    """Пишет по строке на объект теста: настоящее значение, предсказание и их
    разницу.

    ``metrics.json`` сжимает весь тест в четыре числа, а по точкам видно, где
    именно модель ошибается: растёт ли ошибка вместе с целью, есть ли
    выбросы, которые тянут всю метрику. Несколько килобайт рядом с метриками
    превращают непрозрачную оценку в то, что можно посмотреть глазами.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(PREDICTION_COLUMNS))
        for truth, guess in zip(actual, predicted, strict=True):
            writer.writerow([truth, guess, truth - guess])
    return path


def evaluate_model(
    test_path: Path, model_path: Path, metrics_path: Path
) -> dict[str, float]:
    """Считает метрики на тестовой части и записывает их в JSON.

    Именно этот файл читает MLflow при записи запуска, поэтому число в
    интерфейсе трекера и число в ``data/metrics.json`` — одно и то же значение.
    Предсказания для графика DVC пишутся рядом, в ``data/predictions.csv``.
    """
    dataset = load_csv(test_path)
    model = load_model(model_path)
    predictions = predict(model, dataset.features)
    metrics = all_metrics(dataset.targets, predictions)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_predictions(
        metrics_path.parent / "predictions.csv", dataset.targets, predictions
    )
    return metrics
