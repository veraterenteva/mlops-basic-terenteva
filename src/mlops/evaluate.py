"""Стадия оценки: считает метрики обученной модели на тестовой части."""

import json
from pathlib import Path

from mlops.data import load_csv
from mlops.metrics import all_metrics
from mlops.model import load_model, predict


def evaluate_model(
    test_path: Path, model_path: Path, metrics_path: Path
) -> dict[str, float]:
    """Считает метрики на тестовой части и записывает их в JSON.

    Именно этот файл читает MLflow при записи запуска, поэтому число в
    интерфейсе трекера и число в ``data/metrics.json`` — одно и то же значение.
    """
    dataset = load_csv(test_path)
    model = load_model(model_path)
    predictions = predict(model, dataset.features)
    metrics = all_metrics(dataset.targets, predictions)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
