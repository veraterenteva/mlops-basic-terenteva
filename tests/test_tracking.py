"""Тесты учёта экспериментов в MLflow.

Все тесты идут офлайн. MLflow 3.18 не пускает в устаревшее ``file:``-хранилище
без отдельного флага, поэтому используется временная база SQLite: это по-прежнему
обычный локальный файл, без сервера и сети, и именно этот бэкенд рекомендует
сам проект.

Тестов немного, но проверяют они разное: инициализация хранилища занимает
несколько секунд, поэтому связанные проверки делят один запуск там, где это не
размывает смысл теста.
"""

import subprocess
from pathlib import Path

import mlflow
import pytest

from mlops.cli import main
from mlops.config import DEFAULT_PARAMS, Params, Paths
from mlops.experiment import (
    apply_overrides,
    model_summary,
    parse_overrides,
    run_experiment,
)
from mlops.model import ModelConfig, build_model, save_model
from mlops.tracking import (
    DEFAULT_TRACKING_URI,
    RunContext,
    end_run,
    ensure_tracking_server,
    log_artifacts,
    log_data_metadata,
    log_git_metadata,
    log_history,
    log_params_dict,
    resolve_tracking_uri,
    start_run,
)


def sqlite_uri(root: Path) -> str:
    """Возвращает офлайн-адрес SQLite-хранилища внутри ``root``.

    На Windows нужен ``as_posix``: иначе буква диска принимается за схему
    адреса. Так работа с путём собрана в одном месте.
    """
    return "sqlite:///" + (root / "mlflow.db").as_posix()


def runs_of(uri: str, experiment: str) -> list:
    """Возвращает запуски эксперимента по имени.

    ``MlflowClient.search_runs`` принимает только числовые id, поэтому имя
    сначала разрешается в id — так проверки остаются читаемыми.
    """
    client = mlflow.MlflowClient(uri)
    found = client.get_experiment_by_name(experiment)
    assert found is not None, f"experiment {experiment!r} was never created"
    return client.search_runs(experiment_ids=[found.experiment_id])


def make_git_repo(root: Path) -> None:
    """Создаёт репозиторий с одним коммитом, достаточным для git-тегов.

    ``git init`` идёт первым: ``git config user.*`` требует репозиторий, а без
    имени и почты не пройдёт коммит. Тогда дерево осталось бы грязным, и
    проверка ``git.dirty`` ничего бы не значила.
    """
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=root, capture_output=True, check=False)
    for key, value in {"name": "t", "email": "t@example.com"}.items():
        subprocess.run(["git", "config", f"user.{key}", value], cwd=root, check=False)
    (root / "file.txt").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=False)
    subprocess.run(
        ["git", "commit", "-m", "init"], cwd=root, capture_output=True, check=False
    )


@pytest.mark.unit
def test_resolve_tracking_uri_prefers_explicit_argument(monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env:1234")
    assert resolve_tracking_uri("http://explicit:9") == "http://explicit:9"


@pytest.mark.unit
def test_resolve_tracking_uri_falls_back_to_environment(monkeypatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://env:1234")
    assert resolve_tracking_uri(None) == "http://env:1234"


@pytest.mark.unit
def test_resolve_tracking_uri_defaults_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert resolve_tracking_uri(None) == DEFAULT_TRACKING_URI == "http://127.0.0.1:5000"


@pytest.mark.unit
def test_run_context_url_contains_run_id() -> None:
    context = RunContext(
        experiment="e", run_id="abc123", tracking_uri="http://h:1", experiment_id="7"
    )
    assert "abc123" in context.url
    assert context.url == "http://h:1/#/experiments/7/runs/abc123"


@pytest.mark.slow
@pytest.mark.unit
def test_log_git_metadata_writes_branch_and_commit(tmp_path: Path) -> None:
    # Хранилище лежит вне репозитория намеренно: файл базы внутри рабочего
    # дерева сделал бы запуск грязным, и проверка ``git.dirty`` ниже потеряла
    # бы смысл.
    repo = tmp_path / "repo"
    store = tmp_path / "store"
    store.mkdir()
    make_git_repo(repo)
    uri = sqlite_uri(store)

    context = start_run("git-tags", uri)
    try:
        log_git_metadata(repo)
    finally:
        end_run()

    tags = mlflow.MlflowClient(uri).get_run(context.run_id).data.tags
    assert tags["git.branch"] in {"main", "master"}
    assert len(tags["git.commit"]) == 40
    assert tags["git.dirty"] == "false"


@pytest.mark.slow
@pytest.mark.unit
def test_log_data_metadata_parses_dvc_lock(tmp_path: Path) -> None:
    lock = tmp_path / "dvc.lock"
    lock.write_text(
        "schema: '2.0'\n"
        "stages:\n"
        "  generate:\n"
        "    outs:\n"
        "    - path: data/raw.csv\n"
        "      md5: aaa\n"
        "  prepare:\n"
        "    outs:\n"
        "    - path: data/train.csv\n"
        "      md5: bbb\n"
        "    - path: data/test.csv\n"
        "      md5: ccc\n",
        encoding="utf-8",
    )
    uri = sqlite_uri(tmp_path)

    context = start_run("data-tags", uri)
    try:
        log_data_metadata(tmp_path)
        # Нет lock-файла — это тихий пропуск, а не исключение.
        log_data_metadata(tmp_path / "no-such-dir")
    finally:
        end_run()

    tags = mlflow.MlflowClient(uri).get_run(context.run_id).data.tags
    assert tags["data.raw.md5"] == "aaa"
    assert tags["data.train.md5"] == "bbb"
    assert tags["data.test.md5"] == "ccc"


@pytest.mark.slow
@pytest.mark.unit
def test_log_params_history_and_artifacts(tmp_path: Path) -> None:
    # ``hidden_sizes`` склеивается в строку, у ряда по эпохам одна точка на
    # эпоху, итоги лежат под отдельными ключами, а отсутствующий артефакт
    # просто пропускается.
    uri = sqlite_uri(tmp_path)
    artifact = tmp_path / "metrics.json"
    artifact.write_text('{"r2": 1.0}', encoding="utf-8")

    history = {
        "epochs": [
            {"epoch": epoch, "train_loss": 1.0 / epoch, "val_loss": 2.0, "r2": 0.5}
            for epoch in (1, 2, 3)
        ],
        "final": {"epoch": 3, "train_loss": 0.33, "val_loss": 2.0, "r2": 0.5},
    }

    context = start_run("params-tags", uri)
    try:
        log_params_dict({"hidden_sizes": [16, 16], "epochs": 300})
        log_history(history)
        log_artifacts([artifact, tmp_path / "missing.json"])
    finally:
        end_run()

    client = mlflow.MlflowClient(uri)
    run = client.get_run(context.run_id)
    assert run.data.params["hidden_sizes"] == "16,16"
    assert run.data.params["epochs"] == "300"
    assert len(client.get_metric_history(context.run_id, "r2")) == 3
    assert run.data.metrics["final_r2"] == 0.5
    assert [item.path for item in client.list_artifacts(context.run_id)] == [
        "metrics.json"
    ]


@pytest.mark.slow
@pytest.mark.unit
def test_ensure_tracking_server_reports_unreachable_store() -> None:
    with pytest.raises(RuntimeError, match="unreachable"):
        ensure_tracking_server("http://127.0.0.1:59999")


@pytest.mark.unit
def test_parse_overrides_types_and_hidden_sizes() -> None:
    parsed = parse_overrides(["epochs=30", "hidden_sizes=8,8", "learning_rate=0.2"])
    assert parsed == {"epochs": 30, "hidden_sizes": [8, 8], "learning_rate": 0.2}


@pytest.mark.unit
def test_parse_overrides_rejects_data_parameters() -> None:
    # Переопределять можно только параметры обучения: остальные изменили бы
    # данные, не пересоздав выборки.
    with pytest.raises(ValueError, match="cannot override"):
        parse_overrides(["n_samples=1"])
    with pytest.raises(ValueError, match="key=value"):
        parse_overrides(["epochs"])


@pytest.mark.unit
def test_apply_overrides_keeps_reference_types() -> None:
    merged = apply_overrides(DEFAULT_PARAMS, {"epochs": "30", "hidden_sizes": ("4",)})
    assert merged["epochs"] == 30
    assert merged["hidden_sizes"] == [4]
    assert DEFAULT_PARAMS["epochs"] == 300  # исходный словарь не меняется


@pytest.mark.unit
def test_model_summary_reports_architecture_and_versions(tmp_path: Path) -> None:
    config = ModelConfig(n_features=3, hidden_sizes=(8, 4))
    path = tmp_path / "model.pt"
    save_model(path, build_model(config, 0), config)

    summary = model_summary(path)
    assert "RegressionMLP" in summary
    assert "parameters:" in summary
    assert "torch:" in summary
    assert "python:" in summary


@pytest.mark.slow
@pytest.mark.integration
def test_run_experiment_logs_a_complete_run(
    pipeline_root: Path, params: Params, monkeypatch
) -> None:
    from mlops.cli import run_generate, run_prepare

    paths = Paths(root=pipeline_root)
    run_generate(paths)
    run_prepare(paths)

    # SQLite-хранилище кладёт артефакты в ``./mlruns`` рядом с процессом,
    # поэтому тест работает из своей папки и не сорит в репозитории.
    monkeypatch.chdir(pipeline_root)
    (pipeline_root / "dvc.lock").write_text(
        "stages:\n  generate:\n    outs:\n    - path: data/raw.csv\n      md5: aaa\n",
        encoding="utf-8",
    )

    uri = sqlite_uri(pipeline_root)
    fast: Params = {**params, "epochs": 3, "hidden_sizes": [8]}
    result = run_experiment(
        root=pipeline_root,
        params=fast,
        tracking_uri=uri,
        experiment="e2e",
        run_name="e2e-run",
    )

    client = mlflow.MlflowClient(uri)
    run = client.get_run(result["run"].run_id)
    assert run.info.status == "FINISHED"
    assert {"test_mse", "test_rmse", "test_mae", "test_r2"} <= set(run.data.metrics)
    assert run.data.params["hidden_sizes"] == "8"
    assert run.data.tags["data.raw.md5"]
    artifacts = {item.path for item in client.list_artifacts(run.info.run_id)}
    assert {
        "model_summary.txt",
        "model.pt",
        "history.json",
        "metrics.json",
    } <= artifacts
    # Метрика в запуске и метрика, которую вернула функция, — одно число.
    assert result["metrics"]["r2"] == run.data.metrics["test_r2"]


@pytest.mark.slow
@pytest.mark.unit
def test_run_experiment_marks_run_failed_on_error(
    pipeline_root: Path, monkeypatch
) -> None:
    def boom(*args: object, **kwargs: object) -> dict:
        raise RuntimeError("training exploded")

    monkeypatch.setattr("mlops.experiment.train_model", boom)
    uri = sqlite_uri(pipeline_root)

    with pytest.raises(RuntimeError, match="training exploded"):
        run_experiment(
            root=pipeline_root,
            params=DEFAULT_PARAMS,
            tracking_uri=uri,
            experiment="failures",
        )

    # Запуск в состоянии RUNNING скрывает трассировку и путает интерфейс.
    assert [run.info.status for run in runs_of(uri, "failures")] == ["FAILED"]


@pytest.mark.slow
@pytest.mark.unit
def test_track_cli_fails_fast_when_server_is_down(pipeline_root: Path) -> None:
    # ``--root`` принадлежит основному разборщику и должен идти первым.
    with pytest.raises(RuntimeError, match="unreachable"):
        main(
            [
                "--root",
                str(pipeline_root),
                "track",
                "--tracking-uri",
                "http://127.0.0.1:59999",
            ]
        )


@pytest.mark.slow
@pytest.mark.integration
def test_track_cli_runs_pipeline_and_reports_run_url(
    pipeline_root: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(pipeline_root)
    uri = sqlite_uri(pipeline_root)

    assert main(["--root", str(pipeline_root), "track", "--tracking-uri", uri]) == 0
    output = capsys.readouterr().out
    assert "mlflow run url:" in output and "r2:" in output

    run = runs_of(uri, "synthetic-regression")[0]
    assert run.info.status == "FINISHED"
    assert {"test_mse", "test_rmse", "test_mae", "test_r2"} <= set(run.data.metrics)
