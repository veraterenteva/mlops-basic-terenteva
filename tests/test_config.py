"""Тесты конфигурации: параметры пайплайна и пути к файлам.

Здесь живут ``Params`` (схема ``params.yaml``), ``Paths`` (раскладка файлов) и
``load_params`` (чтение с проверкой). DVC считает ``params.yaml`` зависимостью,
поэтому ошибка в этом месте ломает воспроизводимость всего пайплайна, а не
одной стадии.
"""

import pytest

from mlops.cli import default_params_text
from mlops.config import DEFAULT_PARAMS, Paths, load_params


@pytest.mark.unit
def test_paths_layout(tmp_path) -> None:
    # Имена артефактов должны совпадать с объявленными в ``dvc.yaml``.
    paths = Paths(root=tmp_path)
    assert paths.raw == tmp_path / "data" / "raw.csv"
    assert paths.train == tmp_path / "data" / "train.csv"
    assert paths.test == tmp_path / "data" / "test.csv"
    assert paths.scaler == tmp_path / "data" / "scaler.json"
    assert paths.model == tmp_path / "data" / "model.pt"
    assert paths.history == tmp_path / "data" / "history.json"
    assert paths.metrics == tmp_path / "data" / "metrics.json"
    assert paths.params == tmp_path / "params.yaml"


@pytest.mark.unit
def test_load_params_roundtrip(tmp_path) -> None:
    # Текст, который печатает CLI, должен читаться обратно без потерь.
    path = tmp_path / "params.yaml"
    path.write_text(default_params_text(), encoding="utf-8")
    assert load_params(path) == DEFAULT_PARAMS


@pytest.mark.unit
def test_load_params_reads_values(tmp_path) -> None:
    # Целые остаются целыми, дробные сравниваются приближённо, ширины слоёв
    # остаются списком целых.
    path = tmp_path / "params.yaml"
    path.write_text(
        "\n".join(
            [
                "seed: 1",
                "n_samples: 5",
                "n_features: 3",
                "noise: 0.1",
                "test_size: 0.5",
                "hidden_sizes: [8, 4]",
                "epochs: 10",
                "learning_rate: 0.01",
                "batch_size: 8",
                "weight_decay: 0.001",
                "target_column: target",
            ]
        ),
        encoding="utf-8",
    )
    params = load_params(path)
    assert params["seed"] == 1
    assert params["n_samples"] == 5
    assert params["test_size"] == pytest.approx(0.5)
    assert params["hidden_sizes"] == [8, 4]
    assert params["epochs"] == 10
    assert params["learning_rate"] == pytest.approx(0.01)
    assert params["batch_size"] == 8
    assert params["weight_decay"] == pytest.approx(0.001)


@pytest.mark.unit
def test_load_params_rejects_bad_hidden_sizes(tmp_path) -> None:
    # Форма сети задаётся конфигурацией, поэтому одно число вместо списка
    # недопустимо.
    path = tmp_path / "params.yaml"
    path.write_text(
        "\n".join(f"{key}: {value}" for key, value in DEFAULT_PARAMS.items()).replace(
            "hidden_sizes: [16, 16]", "hidden_sizes: 16"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="hidden_sizes"):
        load_params(path)


@pytest.mark.unit
def test_load_params_missing_file(tmp_path) -> None:
    # Тихая подстановка значений по умолчанию скрыла бы сломанную зависимость
    # DVC.
    with pytest.raises(FileNotFoundError):
        load_params(tmp_path / "missing.yaml")


@pytest.mark.unit
def test_load_params_rejects_missing_keys(tmp_path) -> None:
    # Неполный конфиг — явная ошибка со списком пропущенного, иначе стадия
    # упадёт позже с голым KeyError.
    path = tmp_path / "params.yaml"
    path.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing params"):
        load_params(path)


@pytest.mark.unit
def test_load_params_rejects_non_mapping(tmp_path) -> None:
    # YAML-список вместо словаря отклоняется сразу.
    path = tmp_path / "params.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a mapping"):
        load_params(path)
