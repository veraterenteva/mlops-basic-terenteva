"""Стадия обучения: сеть учится на подготовленной train-части.

prepare-стадия записывает ``data/train.csv`` и ``data/test.csv`` уже
стандартизованными, со статистиками в ``data/scaler.json``. Поэтому здесь
``StandardScaler`` повторно не применяется: это дало бы двойное
масштабирование и незаметно разошлось бы с метриками evaluate-стадии. Файл
масштабировщика только читается, чтобы убедиться, что артефакты на диске
относятся к одному запуску; если его нет (например, в тесте подан свой CSV),
проверка пропускается.

Рядом с моделью лежат три файла: ``model.pt`` с весами,
``history.json`` с историей по эпохам для MLflow и тестов и
``history.csv`` с той же историей в плоском виде для графиков DVC. История
пишется дважды, потому что DVC не умеет строить график по вложенному списку
из JSON, а переделывать формат JSON пришлось бы вместе со всеми читателями.
"""

import csv
import json
import random
from pathlib import Path

import torch
from torch import nn

from mlops.config import Params
from mlops.data import Dataset, load_csv, load_scaler
from mlops.metrics import mse as mse_score
from mlops.metrics import r2 as r2_score
from mlops.model import ModelConfig, RegressionMLP, build_model, predict, save_model


def _as_tensor(dataset: Dataset) -> tuple[torch.Tensor, torch.Tensor]:
    """Превращает набор данных в тензоры ``(признаки, целевые значения)``."""
    features = torch.tensor(dataset.features, dtype=torch.float32)
    targets = torch.tensor(dataset.targets, dtype=torch.float32).reshape(-1, 1)
    return features, targets


def _shuffle_batches(n_rows: int, batch_size: int, seed: int) -> list[list[int]]:
    """Возвращает воспроизводимые мини-батчи из номеров строк."""
    indices = list(range(n_rows))
    random.Random(seed).shuffle(indices)
    return [
        indices[start : start + batch_size]
        for start in range(0, len(indices), batch_size)
    ]


def _fit(
    model: RegressionMLP,
    train: Dataset,
    val: Dataset,
    params: Params,
) -> list[dict[str, float]]:
    """Крутит цикл оптимизации и возвращает по записи на эпоху."""
    train_features, train_targets = _as_tensor(train)
    batch_size = max(1, min(params["batch_size"], len(train)))

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    loss_fn = nn.MSELoss()

    history: list[dict[str, float]] = []
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        batches = _shuffle_batches(len(train), batch_size, params["seed"] + epoch)
        for batch in batches:
            rows = torch.tensor(batch)
            features = train_features[rows]
            targets = train_targets[rows]

            optimiser.zero_grad()
            loss = loss_fn(model(features), targets)
            loss.backward()
            optimiser.step()
            epoch_loss += float(loss.item()) * len(batch)

        train_loss = epoch_loss / len(train)
        val_predictions = predict(model, val.features)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": mse_score(val.targets, val_predictions),
                "r2": r2_score(val.targets, val_predictions),
            }
        )
    return history


#: Порядок колонок в ``history.csv``; на него же опирается ``dvc.yaml``.
HISTORY_COLUMNS = ("epoch", "train_loss", "val_loss", "r2")


def write_history_csv(path: Path, epochs: list[dict[str, float]]) -> Path:
    """Записывает историю по эпохам плоским CSV для ``dvc plots``.

    DVC строит график по таблице, где на точку приходится одна строка с
    колонкой ``x``, а вложенный список из JSON такого вида не даёт. Поэтому
    та же история сохраняется второй раз в удобном для DVC виде.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HISTORY_COLUMNS))
        writer.writeheader()
        for record in epochs:
            writer.writerow({column: record[column] for column in HISTORY_COLUMNS})
    return path


def train_model(train_path: Path, model_path: Path, params: Params) -> dict:
    """Обучает регрессор, сохраняет модель и историю, возвращает историю.

    Параметры берутся из ``params.yaml``: ``hidden_sizes``, ``epochs``,
    ``learning_rate``, ``batch_size``, ``weight_decay`` и ``seed``.
    """
    train = load_csv(train_path)
    data_dir = train_path.parent

    # Масштабировщик читается только для сверки: признаки уже стандартизованы.
    scaler_path = data_dir / "scaler.json"
    if scaler_path.exists():
        scaler = load_scaler(scaler_path)
        if len(scaler.means) != train.n_features:
            raise ValueError("scaler and train split have different feature counts")

    test_path = data_dir / "test.csv"
    val = load_csv(test_path) if test_path.exists() else train

    config = ModelConfig(
        n_features=train.n_features,
        hidden_sizes=tuple(int(size) for size in params["hidden_sizes"]),
    )
    model = build_model(config, params["seed"])
    epochs = _fit(model, train, val, params)

    save_model(model_path, model, config)

    history = {
        "epochs": epochs,
        "final": {
            "epoch": epochs[-1]["epoch"] if epochs else 0,
            "train_loss": epochs[-1]["train_loss"] if epochs else 0.0,
            "val_loss": epochs[-1]["val_loss"] if epochs else 0.0,
            "r2": epochs[-1]["r2"] if epochs else 0.0,
        },
    }
    history_path = model_path.parent / "history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    write_history_csv(model_path.parent / "history.csv", epochs)
    return history
