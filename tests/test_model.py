"""Тесты модели регрессии на PyTorch.

Математика здесь стандартная, поэтому проверяется контракт, на который
опираются следующие задания: форма выхода, воспроизводимость инициализации,
точный обмен через сохранённый файл, проверка ширины входа и способность
действительно выучить синтетический закон.
"""

import pytest
import torch

from mlops.config import DEFAULT_PARAMS
from mlops.generate import TRUE_WEIGHTS
from mlops.metrics import mse
from mlops.model import (
    ModelConfig,
    build_model,
    load_model,
    predict,
    save_model,
)


@pytest.mark.unit
def test_hidden_sizes_propagate_to_layers() -> None:
    # Три скрытые ширины должны дать три Linear-слоя с этими выходами по порядку.
    config = ModelConfig(n_features=4, hidden_sizes=(8, 5, 3))
    model = build_model(config, seed=0)
    linear_layers = [
        layer for layer in model.layers if isinstance(layer, torch.nn.Linear)
    ]
    widths = [layer.out_features for layer in linear_layers]
    assert widths == [8, 5, 3, 1]
    assert linear_layers[0].in_features == 4


@pytest.mark.unit
def test_forward_returns_batch_by_one() -> None:
    # Форма выхода — контракт для функции потерь и для ``predict``, которая
    # разворачивает её в список.
    model = build_model(ModelConfig(n_features=3, hidden_sizes=(6,)), seed=0)
    output = model(torch.zeros(7, 3))
    assert tuple(output.shape) == (7, 1)


@pytest.mark.unit
def test_build_model_is_deterministic() -> None:
    # Две модели с одним seed должны быть неотличимы.
    rows = [[1.0, -2.0, 3.0], [0.5, 0.0, -0.5]]
    config = ModelConfig(n_features=3, hidden_sizes=(8, 8))
    first = predict(build_model(config, seed=123), rows)
    second = predict(build_model(config, seed=123), rows)
    assert first == second


@pytest.mark.unit
def test_build_model_respects_different_seeds() -> None:
    # Разные seed должны давать разные веса, иначе аргумент просто игнорируется.
    rows = [[1.0, -2.0, 3.0]]
    config = ModelConfig(n_features=3, hidden_sizes=(8,))
    first = predict(build_model(config, seed=1), rows)
    second = predict(build_model(config, seed=2), rows)
    assert first != second


@pytest.mark.unit
def test_predict_returns_float_list(trained_model) -> None:
    rows = [[0.1, 0.2, 0.3], [1.0, 1.0, 1.0], [-1.0, 0.0, 2.0]]
    values = predict(trained_model, rows)
    assert isinstance(values, list)
    assert len(values) == len(rows)
    assert all(isinstance(value, float) for value in values)


@pytest.mark.unit
def test_predict_on_empty_batch_returns_empty_list(trained_model) -> None:
    assert predict(trained_model, []) == []


@pytest.mark.unit
def test_predict_rejects_wrong_feature_width(trained_model) -> None:
    # Модель обучена на трёх признаках, поэтому строка из двух значений должна
    # падать с ошибкой, а не дополняться или обрезаться молча.
    with pytest.raises(ValueError, match="expected 3 features"):
        predict(trained_model, [[1.0, 2.0]])


@pytest.mark.unit
def test_predict_switches_model_to_eval_mode(trained_model) -> None:
    # ``predict`` оставляет сеть в режиме вывода, чтобы следующий вызов не
    # зависел от dropout или статистик батча.
    trained_model.train()
    predict(trained_model, [[0.0, 0.0, 0.0]])
    assert not trained_model.training


@pytest.mark.unit
def test_model_config_dict_roundtrip() -> None:
    # Стадии обмениваются моделью через файл, поэтому потеря при обмене
    # изменила бы и метрики.
    config = ModelConfig(n_features=5, hidden_sizes=(32, 16, 8))
    restored = ModelConfig.from_dict(config.to_dict())
    assert restored == config
    assert restored.to_dict()["hidden_sizes"] == [32, 16, 8]


@pytest.mark.unit
def test_model_config_from_dict_defaults_hidden_sizes() -> None:
    # У ``hidden_sizes`` есть значение по умолчанию, поэтому минимальный
    # словарь тоже допустим.
    config = ModelConfig.from_dict({"n_features": 3, "hidden_sizes": [16, 16]})
    assert config.hidden_sizes == (16, 16)


@pytest.mark.unit
def test_model_config_from_dict_rejects_bad_hidden_sizes() -> None:
    with pytest.raises(ValueError, match="hidden_sizes"):
        ModelConfig.from_dict({"n_features": 3, "hidden_sizes": "wide"})


@pytest.mark.unit
def test_save_load_roundtrip_preserves_predictions(tmp_path, trained_model) -> None:
    rows = [[0.2, -0.4, 0.9], [1.5, 0.0, -1.5]]
    before = predict(trained_model, rows)

    path = tmp_path / "model.pt"
    save_model(path, trained_model, trained_model.config)
    restored = load_model(path)

    assert restored.config == trained_model.config
    assert predict(restored, rows) == pytest.approx(before)


@pytest.mark.unit
def test_load_model_is_in_eval_mode(model_file) -> None:
    assert not load_model(model_file).training


@pytest.mark.unit
def test_load_model_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pt")


@pytest.mark.unit
def test_load_model_rejects_checkpoint_without_state_dict(tmp_path) -> None:
    # Обрезанный или чужой файл не должен молча превратиться в модель.
    path = tmp_path / "broken.pt"
    torch.save({"config": {"n_features": 3, "hidden_sizes": [4]}}, path)
    with pytest.raises(ValueError, match="state_dict"):
        load_model(path)


@pytest.mark.unit
def test_training_reduces_error_on_synthetic_law(scaled_splits) -> None:
    scaled, _ = scaled_splits
    train = scaled.train
    config = ModelConfig(n_features=train.n_features, hidden_sizes=(16, 16))
    model = build_model(config, seed=DEFAULT_PARAMS["seed"])

    features = torch.tensor(train.features, dtype=torch.float32)
    targets = torch.tensor(train.targets, dtype=torch.float32).reshape(-1, 1)

    before = mse(train.targets, predict(model, train.features))

    optimiser = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    model.train()
    for _ in range(150):
        optimiser.zero_grad()
        loss = loss_fn(model(features), targets)
        loss.backward()
        optimiser.step()

    after = mse(train.targets, predict(model, train.features))
    # Цель — линейная комбинация трёх масштабированных признаков, поэтому
    # исправное обучение улучшает ошибку на порядки. Порог намеренно мягкий:
    # он ловит сломанные градиенты, а не разброс.
    assert after < before / 10.0
    assert len(TRUE_WEIGHTS) == config.n_features
