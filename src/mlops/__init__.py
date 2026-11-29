"""Пакет пайплайна: синтетические данные, регрессор на PyTorch и метрики."""

from mlops.model import (
    ModelConfig,
    RegressionMLP,
    build_model,
    load_model,
    predict,
    save_model,
)

__all__ = [
    "ModelConfig",
    "RegressionMLP",
    "build_model",
    "load_model",
    "predict",
    "save_model",
]
