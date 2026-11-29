"""Пакет пайплайна: синтетические данные, регрессор на PyTorch и метрики.

Имена модели отдаются лениво через :func:`__getattr__`, потому что
``mlops.model`` импортирует torch, а команда ``onnx-predict`` считает строку
через onnxruntime в процессе, где torch не нужен вовсе. При обычном импорте
``from mlops import RegressionMLP`` всё работает как раньше.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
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


def __getattr__(name: str) -> Any:
    """Resolve a re-exported model symbol on first use (PEP 562)."""
    if name in __all__:
        from mlops import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
