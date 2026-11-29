"""Тесты точки входа контейнера: пайплайн без uv, без dvc и без сети.

Модуль проверяется так же, как его запускает ``docker run``: каталог с
``params.yaml``, короткий переопределённый набор эпох и проверка файлов на диске,
а не текста лога. ``MLFLOW_TRACKING_URI`` намеренно убирается из окружения, иначе
офлайн-путь тихо стал бы онлайн-путём и тест начал бы зависеть от живого сервера.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlops import container_train
from mlops.registry import REGISTERED_MODEL_NAME, client_for

#: Артефакты полного прогона generate -> prepare -> train -> evaluate -> export.
EXPECTED_ARTEFACTS = (
    "raw.csv",
    "train.csv",
    "test.csv",
    "scaler.json",
    "stats.json",
    "dataset.json",
    "model.pt",
    "history.json",
    "history.csv",
    "metrics.json",
    "predictions.csv",
    "model.onnx",
)


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Гарантировать офлайн-путь независимо от того, что экспортирует шелл."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


@pytest.mark.slow
@pytest.mark.integration
def test_main_writes_every_artefact_offline(
    pipeline_root: Path, offline: None, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = container_train.main(
        ["--root", str(pipeline_root), "--epochs", "5", "--no-track"]
    )

    assert exit_code == 0
    data_dir = pipeline_root / "data"
    for name in EXPECTED_ARTEFACTS:
        path = data_dir / name
        assert path.exists(), f"{name} was not written"
        assert path.stat().st_size > 0, f"{name} is empty"

    out = capsys.readouterr().out
    assert "container training summary" in out
    assert "epochs=5" in out
    assert "opset=20" in out
    # Главная для контейнера гарантия: прогон прошёл без сервера.
    assert "mlflow      : skipped" in out


@pytest.mark.slow
@pytest.mark.integration
def test_main_respects_the_output_dir(
    pipeline_root: Path, offline: None, tmp_path: Path
) -> None:
    """Артефакты идут в ``--output-dir``, то есть туда, куда монтируется том."""
    output_dir = tmp_path / "volume"
    container_train.main(
        [
            "--root",
            str(pipeline_root),
            "--output-dir",
            str(output_dir),
            "--epochs",
            "2",
            "--no-track",
            "--json",
        ]
    )

    assert (output_dir / "model.onnx").exists()
    assert not (pipeline_root / "data" / "model.onnx").exists()


@pytest.mark.slow
@pytest.mark.integration
def test_run_pipeline_reports_a_passing_parity_check(
    pipeline_root: Path, offline: None
) -> None:
    report = container_train.run_pipeline(root=pipeline_root, epochs=5, track=False)

    assert report["parity"]["passed"] is True
    assert report["parity"]["max_abs_diff"] <= report["parity"]["atol"]
    assert report["opset"] == 20
    assert report["n_features"] == 3
    assert set(report["timings"]) == {
        "generate",
        "prepare",
        "train",
        "evaluate",
        "export",
    }
    assert report["tracking"] is None


@pytest.mark.slow
@pytest.mark.integration
def test_epochs_override_never_rewrites_params_yaml(
    pipeline_root: Path, offline: None
) -> None:
    """Переопределение живёт один прогон; bind mount не должен меняться."""
    before = (pipeline_root / "params.yaml").read_text(encoding="utf-8")

    report = container_train.run_pipeline(root=pipeline_root, epochs=3, track=False)

    after = (pipeline_root / "params.yaml").read_text(encoding="utf-8")
    assert before == after
    assert report["params"]["epochs"] == 3


@pytest.mark.unit
def test_a_non_positive_epoch_override_is_rejected(pipeline_root: Path) -> None:
    with pytest.raises(ValueError, match="epochs must be positive"):
        container_train.run_pipeline(root=pipeline_root, epochs=0, track=False)


@pytest.mark.unit
def test_missing_params_file_fails_with_a_sentence(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="params file not found"):
        container_train.run_pipeline(root=tmp_path, epochs=1, track=False)


@pytest.mark.slow
@pytest.mark.unit
def test_print_summary_mentions_every_stage(
    pipeline_root: Path, offline: None, capsys: pytest.CaptureFixture[str]
) -> None:
    report = container_train.run_pipeline(root=pipeline_root, epochs=2, track=False)
    capsys.readouterr()

    container_train.print_summary(report)

    out = capsys.readouterr().out
    for stage in ("generate", "prepare", "train", "evaluate", "export"):
        assert stage in out
    assert "parity" in out
    assert "skipped (MLFLOW_TRACKING_URI is not set)" in out


# Необязательный путь через MLflow
# ================================
# ``MLFLOW_TRACKING_URI`` превращает контейнер из офлайн-задачи в отслеживаемый
# прогон. Здесь используется временное SQLite-хранилище без сервера и сети:
# контракт — «работает, когда переменная задана», а не «требует сервер».


@pytest.fixture
def tracked_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """Отдельное SQLite-хранилище с артефактами внутри временного каталога."""
    import mlflow

    root = tmp_path_factory.mktemp("container-train-store")
    uri = "sqlite:///" + (root / "mlflow.db").as_posix()
    mlflow.MlflowClient(tracking_uri=uri).create_experiment(
        "synthetic-regression",
        artifact_location=(root / "artifacts").as_uri(),
    )
    return uri


@pytest.mark.slow
@pytest.mark.integration
def test_main_logs_registers_and_promotes_when_a_store_is_configured(
    pipeline_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    tracked_store: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracked_store)

    exit_code = container_train.main(
        [
            "--root",
            str(pipeline_root),
            "--epochs",
            "3",
            "--run-name",
            "container-train-test",
            "--json",
        ]
    )

    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    tracking = report["tracking"]
    assert tracking is not None
    assert tracking["model_name"] == REGISTERED_MODEL_NAME
    assert tracking["alias"] == "champion"
    assert tracking["run_id"]

    # Алиас должен разрешаться в хранилище, а не только печататься. Реестр отдаёт
    # версию числом, а отчёт — строкой, поэтому сравнение приводится к строке.
    client = client_for(tracked_store)
    promoted = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    assert str(promoted.version) == str(tracking["version"])
    assert promoted.tags.get("registered_from") == "container_train"

    run = client.get_run(tracking["run_id"])
    assert run.data.metrics["test_rmse"] > 0.0
    assert run.data.params["epochs"] == "3"


@pytest.mark.slow
@pytest.mark.integration
def test_main_stays_offline_when_the_store_variable_is_absent(
    pipeline_root: Path, offline: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert container_train.main(["--root", str(pipeline_root), "--epochs", "2"]) == 0

    out = capsys.readouterr().out
    assert "mlflow      : skipped" in out
