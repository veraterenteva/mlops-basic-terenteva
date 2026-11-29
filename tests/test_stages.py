"""Тесты стадий пайплайна, по отдельности и всей цепочкой.

Сама сеть проверяется в ``test_model``; здесь важен контракт стадии: какие файлы
она создаёт, что в них пишет и сможет ли следующая стадия взять результат.
"""

import json

import pytest

from mlops.cli import run_all, run_evaluate, run_generate, run_prepare, run_train
from mlops.config import Paths, load_params
from mlops.data import load_csv, load_scaler
from mlops.model import load_model, predict


@pytest.mark.integration
def test_generate_stage_creates_raw_file(pipeline_root) -> None:
    # raw.csv существует и содержит ровно n_samples строк.
    paths = Paths(root=pipeline_root)
    assert run_generate(paths).exists()
    assert len(load_csv(paths.raw)) == load_params(paths.params)["n_samples"]


@pytest.mark.integration
def test_prepare_stage_creates_splits_and_scaler(pipeline_root) -> None:
    paths = Paths(root=pipeline_root)
    run_generate(paths)
    train_path, test_path, scaler_path = run_prepare(paths)

    assert train_path.exists()
    assert test_path.exists()
    assert scaler_path.exists()

    train = load_csv(train_path)
    test = load_csv(test_path)
    raw = load_csv(paths.raw)
    # Инвариант, который ловит ошибку на единицу при разбиении.
    assert len(train) + len(test) == len(raw)

    scaler = load_scaler(scaler_path)
    assert len(scaler.means) == raw.n_features


@pytest.mark.integration
def test_train_stage_creates_model_and_history(pipeline_root) -> None:
    # Сохранённые файлы должны описывать ту же модель, которую вернула стадия,
    # иначе evaluate оценит что-то, что не обучалось.
    paths = Paths(root=pipeline_root)
    run_generate(paths)
    run_prepare(paths)
    history = run_train(paths)

    params = load_params(paths.params)
    assert paths.model.exists()
    assert paths.history.exists()

    model = load_model(paths.model)
    assert model.config.n_features == params["n_features"]
    assert list(model.config.hidden_sizes) == params["hidden_sizes"]

    on_disk = json.loads(paths.history.read_text(encoding="utf-8"))
    assert on_disk == history
    assert len(on_disk["epochs"]) == params["epochs"]
    assert [record["epoch"] for record in on_disk["epochs"]] == list(
        range(1, params["epochs"] + 1)
    )


@pytest.mark.integration
def test_train_stage_reduces_loss(pipeline_root) -> None:
    # Историю потом запишет MLflow, поэтому важны и её форма, и направление:
    # потеря должна действительно падать.
    paths = Paths(root=pipeline_root)
    run_generate(paths)
    run_prepare(paths)
    history = run_train(paths)

    first = history["epochs"][0]["train_loss"]
    last = history["epochs"][-1]["train_loss"]
    assert last < first / 10.0
    assert history["final"]["train_loss"] == pytest.approx(last)
    assert history["final"]["r2"] > 0.9


@pytest.mark.integration
def test_train_stage_predicts_test_split(pipeline_root) -> None:
    # Сохранённая модель должна принимать тестовую часть без переделки формы.
    paths = Paths(root=pipeline_root)
    run_generate(paths)
    run_prepare(paths)
    run_train(paths)

    model = load_model(paths.model)
    test = load_csv(paths.test)
    assert len(predict(model, test.features)) == len(test)


@pytest.mark.integration
def test_evaluate_stage_creates_metrics(pipeline_root) -> None:
    # JSON-файл — контракт для DVC и для человека, поэтому его содержимое
    # должно совпадать с возвращённым словарём.
    paths = Paths(root=pipeline_root)
    run_generate(paths)
    run_prepare(paths)
    run_train(paths)
    metrics = run_evaluate(paths)

    assert set(metrics) == {"mse", "rmse", "mae", "r2"}
    saved = json.loads(paths.metrics.read_text(encoding="utf-8"))
    assert saved == pytest.approx(metrics)


@pytest.mark.integration
def test_full_pipeline_reaches_high_r2(pipeline_root) -> None:
    paths = Paths(root=pipeline_root)
    metrics = run_all(paths)
    # Данные линейны по построению, поэтому R2 обязан быть высоким. Порог
    # заметно ниже наблюдённых ~0.99: это защита от регрессии, а не цель.
    assert metrics["r2"] > 0.9
    assert metrics["mse"] >= 0.0
    assert metrics["rmse"] == pytest.approx(metrics["mse"] ** 0.5)


@pytest.mark.integration
def test_pipeline_is_reproducible(pipeline_root) -> None:
    # Повторный прогон с теми же параметрами даёт те же метрики — на этом
    # держится доверие к пайплайну DVC.
    paths = Paths(root=pipeline_root)
    first = run_all(paths)
    second = run_all(paths)
    assert first == pytest.approx(second)


@pytest.mark.integration
def test_pipeline_rejects_bad_test_size_override(pipeline_root) -> None:
    # Переопределение проверяется так же строго, как значение в params.yaml.
    paths = Paths(root=pipeline_root)
    with pytest.raises(ValueError, match="between 0 and 1"):
        run_all(paths, test_size=2.0)


@pytest.mark.integration
def test_pipeline_accepts_test_size_override(pipeline_root) -> None:
    # Переопределение должно дойти до params.yaml и изменить само разбиение.
    paths = Paths(root=pipeline_root)
    run_all(paths, test_size=0.4)
    assert load_params(paths.params)["test_size"] == pytest.approx(0.4)
    test = load_csv(paths.test)
    train = load_csv(paths.train)
    assert len(test) / (len(test) + len(train)) == pytest.approx(0.4, abs=0.05)
