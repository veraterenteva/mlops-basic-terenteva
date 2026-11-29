"""Метрики регрессии, посчитанные без внешних библиотек."""

from collections.abc import Sequence


def _validate(actual: Sequence[float], predicted: Sequence[float]) -> None:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    if not actual:
        raise ValueError("inputs must not be empty")


def mse(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Средний квадрат ошибки."""
    _validate(actual, predicted)
    return sum((a - p) ** 2 for a, p in zip(actual, predicted, strict=True)) / len(
        actual
    )


def rmse(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Корень из среднего квадрата ошибки."""
    return mse(actual, predicted) ** 0.5


def mae(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Средняя абсолютная ошибка."""
    _validate(actual, predicted)
    return sum(abs(a - p) for a, p in zip(actual, predicted, strict=True)) / len(actual)


def r2(actual: Sequence[float], predicted: Sequence[float]) -> float:
    """Коэффициент детерминации.

    Если у целевых значений нет разброса, долю объяснённой дисперсии посчитать
    нельзя, поэтому возвращается ``0.0``.
    """
    _validate(actual, predicted)
    mean_actual = sum(actual) / len(actual)
    total = sum((a - mean_actual) ** 2 for a in actual)
    if total == 0.0:
        return 0.0
    residual = sum((a - p) ** 2 for a, p in zip(actual, predicted, strict=True))
    return 1.0 - residual / total


def all_metrics(
    actual: Sequence[float], predicted: Sequence[float]
) -> dict[str, float]:
    """Считает все метрики сразу."""
    return {
        "mse": mse(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mae": mae(actual, predicted),
        "r2": r2(actual, predicted),
    }
