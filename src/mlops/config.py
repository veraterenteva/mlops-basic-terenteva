"""Параметры пайплайна и пути к файлам проекта."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import yaml


class Params(TypedDict):
    """Параметры из ``params.yaml``, которые отслеживает DVC."""

    seed: int
    n_samples: int
    n_features: int
    noise: float
    test_size: float
    hidden_sizes: list[int]
    epochs: int
    learning_rate: float
    batch_size: int
    weight_decay: float
    target_column: str


DEFAULT_PARAMS: Params = {
    "seed": 42,
    "n_samples": 200,
    "n_features": 3,
    "noise": 0.5,
    "test_size": 0.2,
    "hidden_sizes": [16, 16],
    "epochs": 300,
    "learning_rate": 0.05,
    "batch_size": 32,
    "weight_decay": 1e-4,
    "target_column": "target",
}


@dataclass(frozen=True)
class Paths:
    """Раскладка файлов пайплайна относительно его рабочей папки."""

    root: Path

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data_dir / "raw.csv"

    @property
    def train(self) -> Path:
        return self.data_dir / "train.csv"

    @property
    def test(self) -> Path:
        return self.data_dir / "test.csv"

    @property
    def scaler(self) -> Path:
        return self.data_dir / "scaler.json"

    @property
    def model(self) -> Path:
        return self.data_dir / "model.pt"

    @property
    def onnx(self) -> Path:
        """ONNX translation of ``model.pt``, written by the export stage."""
        return self.data_dir / "model.onnx"

    @property
    def history(self) -> Path:
        return self.data_dir / "history.json"

    @property
    def metrics(self) -> Path:
        return self.data_dir / "metrics.json"

    @property
    def history_csv(self) -> Path:
        return self.data_dir / "history.csv"

    @property
    def predictions(self) -> Path:
        return self.data_dir / "predictions.csv"

    @property
    def stats(self) -> Path:
        return self.data_dir / "stats.json"

    @property
    def dataset(self) -> Path:
        return self.data_dir / "dataset.json"

    @property
    def params(self) -> Path:
        return self.root / "params.yaml"


def load_params(path: Path) -> Params:
    """Читает ``params.yaml`` и проверяет, что в нём есть все нужные ключи."""
    if not path.exists():
        raise FileNotFoundError(f"params file not found: {path}")

    with path.open(encoding="utf-8") as handle:
        raw: Any = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("params file must contain a mapping")

    missing = [key for key in DEFAULT_PARAMS if key not in raw]
    if missing:
        raise ValueError(f"missing params: {', '.join(missing)}")

    hidden_sizes = raw["hidden_sizes"]
    if not isinstance(hidden_sizes, (list, tuple)):
        raise ValueError("hidden_sizes must be a list of ints")

    params: Params = {
        "seed": int(raw["seed"]),
        "n_samples": int(raw["n_samples"]),
        "n_features": int(raw["n_features"]),
        "noise": float(raw["noise"]),
        "test_size": float(raw["test_size"]),
        "hidden_sizes": [int(size) for size in hidden_sizes],
        "epochs": int(raw["epochs"]),
        "learning_rate": float(raw["learning_rate"]),
        "batch_size": int(raw["batch_size"]),
        "weight_decay": float(raw["weight_decay"]),
        "target_column": str(raw["target_column"]),
    }
    return params
