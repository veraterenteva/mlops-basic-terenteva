"""Сквозные тесты: весь пайплайн через командную строку.

Проверяется точка входа, которую DVC вызывает для каждой стадии. Тесты гоняют
её так же, как пользователь: с флагами, во временной папке, и затем смотрят на
результат на диске. Только этот уровень ловит ошибки связывания: неверные пути,
забытый вызов стадии или расхождение аргументов CLI с ``dvc.yaml``. Отдельно
проверяется, что подкоманда ``stats`` печатает те же числа, которые записала
prepare-стадия.
"""

import json
from pathlib import Path

import pytest

from mlops.cli import main, run_train
from mlops.config import Paths, load_params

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
)


@pytest.mark.e2e
def test_cli_all_produces_every_artifact(pipeline_root: Path) -> None:
    # Одна команда ведёт систему от пустой папки до готовых метрик.
    exit_code = main(["--root", str(pipeline_root), "all"])

    assert exit_code == 0
    data_dir = pipeline_root / "data"
    for name in EXPECTED_ARTEFACTS:
        assert (data_dir / name).exists(), f"missing artefact: {name}"


@pytest.mark.e2e
def test_cli_all_writes_valid_metrics(pipeline_root: Path) -> None:
    main(["--root", str(pipeline_root), "all"])

    payload = json.loads(
        (pipeline_root / "data" / "metrics.json").read_text(encoding="utf-8")
    )
    # Набор ключей — контракт для DVC и для человека.
    assert set(payload) == {"mse", "rmse", "mae", "r2"}
    # Данные линейны, поэтому исправный прогон не может дать низкий R2.
    assert payload["r2"] > 0.9
    # Даже прочитанный из файла RMSE остаётся корнем из MSE.
    assert payload["rmse"] == pytest.approx(payload["mse"] ** 0.5)


@pytest.mark.e2e
def test_cli_all_writes_epoch_history(pipeline_root: Path) -> None:
    # Историю потом запишет MLflow, поэтому в ней должна быть одна запись на
    # настроенную эпоху и совпадающая с ней сводка.
    main(["--root", str(pipeline_root), "all"])

    history = json.loads(
        (pipeline_root / "data" / "history.json").read_text(encoding="utf-8")
    )
    epochs = load_params(pipeline_root / "params.yaml")["epochs"]
    assert len(history["epochs"]) == epochs
    assert set(history["epochs"][0]) == {"epoch", "train_loss", "val_loss", "r2"}
    assert history["final"]["epoch"] == epochs


@pytest.mark.e2e
def test_cli_runs_stages_separately(pipeline_root: Path) -> None:
    # Стадии работают и по одной, в порядке зависимостей — ровно так их
    # вызывает DVC.
    for stage in ("generate", "prepare", "train", "evaluate"):
        assert main(["--root", str(pipeline_root), stage]) == 0

    assert (pipeline_root / "data" / "model.pt").exists()
    assert (pipeline_root / "data" / "metrics.json").exists()


@pytest.mark.e2e
def test_run_train_returns_history(pipeline_root: Path) -> None:
    # Ветка train печатает сводку по возвращённой истории, поэтому возвращаться
    # должен сам словарь истории.
    assert main(["--root", str(pipeline_root), "generate"]) == 0
    assert main(["--root", str(pipeline_root), "prepare"]) == 0

    history = run_train(Paths(root=pipeline_root))
    assert "epochs" in history and "final" in history


@pytest.mark.e2e
def test_cli_all_accepts_test_size_override(pipeline_root: Path) -> None:
    # Флаг должен дойти до params.yaml.
    assert main(["--root", str(pipeline_root), "all", "--test-size", "0.3"]) == 0
    params_text = (pipeline_root / "params.yaml").read_text(encoding="utf-8")
    assert "test_size: 0.3" in params_text


@pytest.mark.e2e
def test_cli_stats_prints_prepared_summary(pipeline_root: Path, capsys) -> None:
    main(["--root", str(pipeline_root), "all"])
    # Вывод команды all не нужен: проверяем только ответ stats.
    capsys.readouterr()

    assert main(["--root", str(pipeline_root), "stats"]) == 0
    output = capsys.readouterr().out
    assert "rows=40" in output
    assert "features=3" in output
    assert "f0" in output

    payload = json.loads(
        (pipeline_root / "data" / "stats.json").read_text(encoding="utf-8")
    )
    assert payload["n_rows"] == 40


@pytest.mark.e2e
def test_cli_requires_a_command() -> None:
    # Без обязательной подкоманды argparse завершает процесс, а не молчит.
    with pytest.raises(SystemExit):
        main([])
