"""Один учтённый эксперимент: обучение, оценка и запись всего в MLflow.

Это единственное место, где обучение встречается с MLflow. ``mlops.train`` и
``mlops.evaluate`` остаются независимыми от трекера, поэтому стадии DVC
работают без сервера, а ``run_experiment`` вызывает только подкоманда
``track``.

Два правила соблюдаются намеренно. Переопределения действуют только на запуск:
``params.yaml`` остаётся единственным источником правды для DVC, поэтому
значение из командной строки никогда не попадает на диск. И даже при ошибке
запуск закрывается — со статусом ``FAILED``, а исключение уходит дальше как
есть: запуск, оставленный в состоянии ``RUNNING``, скрывает трассировку.
"""

import platform
from pathlib import Path
from typing import Any, cast

import torch

from mlops.config import Params, Paths
from mlops.evaluate import evaluate_model
from mlops.model import RegressionMLP, load_model
from mlops.tracking import (
    RunContext,
    end_run,
    log_artifacts,
    log_data_metadata,
    log_git_metadata,
    log_history,
    log_model_config,
    log_params_dict,
    log_test_metrics,
    log_text_artifact,
    log_torch_model,
    start_run,
)
from mlops.train import train_model

#: Параметры, влияющие только на обучение, поэтому их можно менять для одного
#: запуска: подготовленные части выборки при этом остаются прежними.
TRAIN_OVERRIDABLE_PARAMS = frozenset(
    {"hidden_sizes", "epochs", "learning_rate", "batch_size", "weight_decay", "seed"}
)


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """Превращает ``["epochs=30", "hidden_sizes=[4]"]`` в словарь с типами.

    Значения разбираются через ``yaml.safe_load``, поэтому числа и списки
    сохраняют свой тип. Для списков допускается и запись через запятую
    (``hidden_sizes=8,8``), её проще набрать в командной строке. Неизвестные
    ключи и параметры данных отклоняются: переопределение ``n_samples``
    изменило бы данные, не пересоздав выборки.
    """
    import yaml

    overrides: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must look like key=value, got {pair!r}")
        key, raw = (part.strip() for part in pair.split("=", 1))
        if key not in TRAIN_OVERRIDABLE_PARAMS:
            allowed = ", ".join(sorted(TRAIN_OVERRIDABLE_PARAMS))
            raise ValueError(f"cannot override {key!r}; allowed: {allowed}")

        value: Any = yaml.safe_load(raw)
        if key == "hidden_sizes" and isinstance(value, (str, int)):
            value = [int(part) for part in str(value).split(",") if part.strip()]
        overrides[key] = value
    return overrides


def apply_overrides(params: Params, overrides: dict[str, Any]) -> Params:
    """Возвращает копию ``params``, где значения приведены к типу исходных."""
    merged: dict[str, Any] = dict(params)
    # Для поиска нужен обычный dict: TypedDict индексируется только литеральным
    # ключом, а ключи переопределений известны лишь во время работы.
    reference_by_key: dict[str, Any] = dict(params)
    for key, value in overrides.items():
        reference = reference_by_key[key]
        if isinstance(reference, int) and not isinstance(reference, bool):
            merged[key] = int(value)
        elif isinstance(reference, float):
            merged[key] = float(value)
        elif isinstance(reference, list):
            merged[key] = [int(item) for item in value]
        else:
            merged[key] = str(value)
    return cast("Params", merged)


def model_summary(model_path: Path) -> str:
    """Описывает сохранённую архитектуру, её размер и версии окружения."""
    model = load_model(model_path)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return "\n".join(
        [
            f"class: {str(RegressionMLP)}",
            f"config: {model.config.to_dict()}",
            f"parameters: {parameter_count}",
            f"python: {platform.python_version()}",
            f"torch: {torch.__version__}",
            "",
            str(model),
            "",
        ]
    )


def _artifact_paths(paths: Paths) -> list[Path]:
    """Перечисляет артефакты для загрузки, включая ``dvc.lock``, если он есть."""
    candidates = [
        paths.model,
        paths.history,
        paths.metrics,
        paths.params,
        paths.root / "dvc.lock",
    ]
    return candidates


def run_experiment(
    root: Path,
    params: Params,
    tracking_uri: str,
    experiment: str,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Обучает, оценивает и записывает запуск; возвращает метрики и контекст.

    Стадии данных вызывающий запускает сам: ``generate`` и ``prepare`` идут
    раньше, как в пайплайне DVC. Метаданные git и DVC снимаются до обучения,
    чтобы запуск описывал состояние, с которого начали работу.
    """
    paths = Paths(root=root)
    context: RunContext = start_run(
        experiment=experiment, tracking_uri=tracking_uri, run_name=run_name
    )
    try:
        log_params_dict(dict(params))
        log_git_metadata(root)
        log_data_metadata(root)

        history = train_model(paths.train, paths.model, params)
        log_history(history)

        metrics = evaluate_model(paths.test, paths.model, paths.metrics)
        log_test_metrics(metrics)

        log_text_artifact("model_summary.txt", model_summary(paths.model))
        log_artifacts(_artifact_paths(paths))
        _log_registry_ready_model(paths.model)
    except BaseException:
        end_run("FAILED")
        raise

    end_run("FINISHED")
    return {"metrics": metrics, "run": context, "history": history}


def _log_registry_ready_model(model_path: Path) -> None:
    """Складывает обученную модель в запуск так, как её ждёт реестр.

    Регистрация здесь намеренно не делается: это отдельный шаг CLI
    (:func:`mlops.registry.register_from_run`), иначе каждый эксперимент
    становился бы кандидатом в рабочую модель. Обе записи идут вместе, потому
    что завершённый запуск без загружаемой модели — это ошибка, которая
    всплывёт только при перезапуске сервиса.
    """
    model = load_model(model_path)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    log_model_config(model.config, parameter_count)
    log_torch_model(model, model.config.n_features)
