"""Тесты метрик регрессии.

Блок метрик превращает предсказания в числа из ``data/metrics.json``. По ним
решают, достаточно ли хороша модель, поэтому неверная формула не упала бы, а
тихо занизила или завысила качество.
"""

import pytest

from mlops.metrics import all_metrics, mae, mse, r2, rmse


@pytest.mark.unit
@pytest.mark.parametrize(
    ("actual", "predicted", "expected_mse", "expected_mae"),
    [
        # Идеальное предсказание даёт ноль по обеим метрикам.
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.0, 0.0),
        # Предсказание среднего: остатки 1/1/1, поэтому MSE == MAE.
        ([1.0, 2.0, 3.0], [2.0, 2.0, 2.0], 2.0 / 3.0, 2.0 / 3.0),
        # Квадрат наказывает большие ошибки: 3^2 = 9 против |3| = 3.
        ([0.0, 0.0], [3.0, -3.0], 9.0, 3.0),
        # Граничная длина: один элемент.
        ([10.0], [12.0], 4.0, 2.0),
    ],
)
def test_mse_and_mae(
    actual: list[float],
    predicted: list[float],
    expected_mse: float,
    expected_mae: float,
) -> None:
    assert mse(actual, predicted) == pytest.approx(expected_mse)
    assert mae(actual, predicted) == pytest.approx(expected_mae)


@pytest.mark.unit
def test_rmse_is_square_root_of_mse() -> None:
    # RMSE — не отдельная формула, а корень из MSE. Тест закрепляет эту связь,
    # чтобы две метрики не разошлись.
    actual = [1.0, 2.0, 3.0]
    predicted = [1.5, 1.5, 3.5]
    assert rmse(actual, predicted) == pytest.approx(mse(actual, predicted) ** 0.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("actual", "predicted", "expected"),
    [
        # Идеальное предсказание не оставляет остатка, значит R2 равен 1.
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0),
        # RSS = 0.5, TSS = 2.0, отсюда 1 - 0.5 / 2.0 = 0.75.
        ([1.0, 2.0, 3.0], [1.5, 2.0, 2.5], 0.75),
        # Предсказание среднего делает RSS равным TSS, поэтому R2 ровно 0.
        ([1.0, 2.0, 3.0], [2.0, 2.0, 2.0], 0.0),
        # Нулевой разброс цели: долю посчитать нельзя, по договорённости
        # возвращается ноль.
        ([2.0, 2.0, 2.0], [1.0, 2.0, 3.0], 0.0),
    ],
)
def test_r2(actual: list[float], predicted: list[float], expected: float) -> None:
    assert r2(actual, predicted) == pytest.approx(expected)


@pytest.mark.unit
def test_all_metrics_returns_every_key() -> None:
    # Набор ключей — контракт: evaluate пишет его в JSON, а DVC читает.
    metrics = all_metrics([1.0, 2.0], [1.0, 3.0])
    assert set(metrics) == {"mse", "rmse", "mae", "r2"}
    # Остатки 0 и -1, поэтому MSE = (0 + 1) / 2 = 0.5.
    assert metrics["mse"] == pytest.approx(0.5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("actual", "predicted", "message"),
    [
        # Сравнивать нечего.
        ([], [], "must not be empty"),
        # Два фактических значения и одно предсказание.
        ([1.0, 2.0], [1.0], "same length"),
    ],
)
def test_metrics_validate_input(
    actual: list[float], predicted: list[float], message: str
) -> None:
    # У всех четырёх метрик одна общая проверка, поэтому ошибка в размерах не
    # проскочит только у одной из них.
    for metric in (mse, rmse, mae, r2):
        with pytest.raises(ValueError, match=message):
            metric(actual, predicted)
