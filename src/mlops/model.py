"""Небольшая полносвязная сеть на PyTorch для регрессии.

Масштабирование признаков здесь не выполняется: prepare-стадия уже сохраняет
стандартизованные train и test, поэтому сеть обучается и предсказывает в одном
и том же масштабе. Файл ``data/scaler.json`` пока только читается, но позже
понадобится сервису, чтобы преобразовать сырой запрос так же, как данные.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    """Форма сети: число входов и ширины скрытых слоёв.

    Ширины хранятся кортежем, поэтому конфигурацию можно без опаски передавать
    между обучением и сохранённым файлом: её нельзя случайно изменить.
    """

    n_features: int
    hidden_sizes: tuple[int, ...] = (16, 16)

    def to_dict(self) -> dict[str, Any]:
        """Превращает конфигурацию в словарь из простых типов."""
        return {
            "n_features": self.n_features,
            "hidden_sizes": list(self.hidden_sizes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelConfig":
        """Восстанавливает конфигурацию из словаря простых типов."""
        hidden_sizes = payload["hidden_sizes"]
        if not isinstance(hidden_sizes, (list, tuple)):
            raise ValueError("hidden_sizes must be a list of ints")
        return cls(
            n_features=int(payload["n_features"]),
            hidden_sizes=tuple(int(size) for size in hidden_sizes),
        )


class RegressionMLP(nn.Module):
    """Полносвязный регрессор: вход, скрытые слои с ReLU и один выход."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        width = config.n_features
        for hidden in config.hidden_sizes:
            layers.append(nn.Linear(width, hidden))
            layers.append(nn.ReLU())
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

    # torch объявляет Module.forward записываемым атрибутом, поэтому ty считает
    # переопределение ошибкой. Переопределять forward — штатный способ
    # расширения PyTorch, так что диагностика подавлена, а не обойдена.
    def forward(self, features: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        """Превращает тензор ``(batch, n_features)`` в тензор ``(batch, 1)``."""
        return self.layers(features)


def build_model(config: ModelConfig, seed: int) -> RegressionMLP:
    """Создаёт сеть с воспроизводимыми весами.

    ``torch.manual_seed`` вызывается до создания слоёв, поэтому два вызова с
    одним seed начинают с одинаковых параметров. Детерминированные алгоритмы
    включены тоже: используемые здесь операции и так считаются одинаково, но
    будущие слои не смогут незаметно внести случайность.
    """
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    return RegressionMLP(config)


def save_model(path: Path, model: RegressionMLP, config: ModelConfig) -> None:
    """Сохраняет веса и описание архитектуры в один файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config.to_dict()}, path)


def load_model(path: Path) -> RegressionMLP:
    """Собирает модель из файла, который записала :func:`save_model`."""
    if not path.exists():
        raise FileNotFoundError(f"model not found: {path}")

    payload: Any = torch.load(path, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError("model file does not contain a state_dict")

    config = ModelConfig.from_dict(payload["config"])
    model = RegressionMLP(config)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


def predict(model: RegressionMLP, features: Sequence[Sequence[float]]) -> list[float]:
    """Предсказывает значения для набора строк и возвращает список float.

    Ширина строки проверяется явно: экспорт в ONNX и сервис должны получить
    понятную ошибку, а не молча обрезанный вход.
    """
    for row in features:
        if len(row) != model.config.n_features:
            raise ValueError(
                f"expected {model.config.n_features} features per row, got {len(row)}"
            )

    if not features:
        return []

    model.eval()
    with torch.no_grad():
        tensor = torch.tensor(
            [[float(value) for value in row] for row in features],
            dtype=torch.float32,
        )
        outputs = model(tensor)
    return [float(value) for value in outputs.reshape(-1).tolist()]
