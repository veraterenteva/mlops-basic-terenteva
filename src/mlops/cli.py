"""Командная строка для всех стадий пайплайна.

Каждая стадия DVC вызывает одну и ту же точку входа со своей подкомандой,
поэтому тесты проходят пайплайн так же, как пользователь.

``generate``, ``prepare``, ``train``, ``evaluate`` и ``all`` — это стадии DVC,
и MLflow им не нужен. ``track`` — надстройка: она прогоняет те же четыре
стадии и затем записывает результат в MLflow. MLflow импортируется лениво
внутри этой ветки, так что обычная стадия не платит за импорт и не требует
запущенного сервера.
"""

import argparse
from pathlib import Path

from mlops.config import DEFAULT_PARAMS, Paths, load_params
from mlops.data import prepare_dataset
from mlops.evaluate import evaluate_model
from mlops.generate import generate_dataset
from mlops.train import train_model


def default_params_text() -> str:
    """Возвращает содержимое ``params.yaml`` для свежего клона."""
    return "\n".join(f"{key}: {value}" for key, value in DEFAULT_PARAMS.items()) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Создаёт разборщик аргументов."""
    parser = argparse.ArgumentParser(
        prog="mlops",
        description=(
            "Synthetic regression pipeline: generate, prepare, train, evaluate."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="pipeline working directory (default: current directory)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("generate", help="create the raw synthetic dataset")
    subparsers.add_parser("prepare", help="clean, split and scale the dataset")
    subparsers.add_parser("train", help="fit the PyTorch regressor")
    subparsers.add_parser("evaluate", help="score the model and write metrics")

    all_stages = subparsers.add_parser("all", help="run every stage in order")
    all_stages.add_argument(
        "--test-size",
        type=float,
        default=None,
        help="override test_size from params.yaml",
    )

    track = subparsers.add_parser(
        "track",
        help="run every stage and record the result in MLflow",
    )
    track.add_argument(
        "--tracking-uri",
        default=None,
        help=(
            "MLflow tracking store; default: $MLFLOW_TRACKING_URI or "
            "http://127.0.0.1:5000"
        ),
    )
    track.add_argument(
        "--experiment",
        default="synthetic-regression",
        help="MLflow experiment name (default: synthetic-regression)",
    )
    track.add_argument(
        "--run-name",
        default=None,
        help="human-readable run name shown in the MLflow UI",
    )
    track.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "override a train-only parameter for this run only, without "
            "editing params.yaml (repeatable, e.g. --override epochs=30)"
        ),
    )
    return parser


def run_generate(paths: Paths) -> Path:
    """Запускает стадию generate."""
    params = load_params(paths.params)
    return generate_dataset(params, paths.raw)


def run_prepare(paths: Paths) -> tuple[Path, Path, Path]:
    """Запускает стадию prepare."""
    params = load_params(paths.params)
    return prepare_dataset(
        raw_path=paths.raw,
        params_seed=params["seed"],
        test_size=params["test_size"],
        data_dir=paths.data_dir,
    )


def run_train(paths: Paths) -> dict:
    """Запускает стадию train и возвращает историю по эпохам."""
    params = load_params(paths.params)
    return train_model(paths.train, paths.model, params)


def run_evaluate(paths: Paths) -> dict[str, float]:
    """Запускает стадию evaluate."""
    return evaluate_model(paths.test, paths.model, paths.metrics)


def run_all(paths: Paths, test_size: float | None = None) -> dict[str, float]:
    """Прогоняет все стадии по порядку и возвращает итоговые метрики."""
    run_generate(paths)
    params = load_params(paths.params)
    if test_size is not None:
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size must be between 0 and 1")
        params = {**params, "test_size": test_size}
        paths.params.write_text(
            "\n".join(f"{key}: {value}" for key, value in params.items()) + "\n",
            encoding="utf-8",
        )
    run_prepare(paths)
    run_train(paths)
    return run_evaluate(paths)


def run_track(
    paths: Paths,
    tracking_uri: str,
    experiment: str,
    run_name: str | None = None,
    overrides: dict | None = None,
) -> dict:
    """Прогоняет четыре стадии и записывает весь прогон в MLflow.

    В отличие от ``all``, команде нужен доступный трекер: проверка идёт до
    обучения. Запуск, который минуту учился и только потом узнал, что писать
    некуда, хуже, чем сразу выданная команда для копирования.
    """
    from mlops.experiment import apply_overrides, run_experiment
    from mlops.tracking import ensure_tracking_server

    ensure_tracking_server(tracking_uri)
    run_generate(paths)
    run_prepare(paths)

    params = load_params(paths.params)
    if overrides:
        params = apply_overrides(params, overrides)

    try:
        return run_experiment(
            root=paths.root,
            params=params,
            tracking_uri=tracking_uri,
            experiment=experiment,
            run_name=run_name,
        )
    finally:
        _restore_pipeline_artefacts(paths)


def _restore_pipeline_artefacts(paths: Paths) -> None:
    """Переобучает модель по параметрам, которые лежат на диске.

    Переопределение действует только на учтённый запуск, а файлы в ``data/``
    общие с DVC. Модель на 30 эпох, оставленная после сравнения, разошлась бы
    с ``params.yaml``, и следующий ``dvc status`` показал бы лишнее изменение.
    """
    if not paths.train.exists():
        return
    run_train(paths)
    run_evaluate(paths)


def _print_history(history: dict) -> None:
    """Печатает короткую сводку обучения вместо строки на эпоху."""
    epochs = history.get("epochs", [])
    final = history.get("final", {})
    if not epochs:
        print("train: no epochs recorded")
        return
    first = epochs[0]
    print(
        f"train: {len(epochs)} epochs, {first['train_loss']:.6f} -> "
        f"{final['train_loss']:.6f} train_loss, "
        f"val_r2 {final['r2']:.6f}"
    )


def main(argv: list[str] | None = None) -> int:
    """Точка входа для ``python -m mlops.cli``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = Paths(root=args.root)

    match args.command:
        case "generate":
            run_generate(paths)
        case "prepare":
            run_prepare(paths)
        case "train":
            _print_history(run_train(paths))
        case "evaluate":
            metrics = run_evaluate(paths)
            for name, value in metrics.items():
                print(f"{name}: {value:.6f}")
        case "all":
            metrics = run_all(paths, test_size=args.test_size)
            for name, value in metrics.items():
                print(f"{name}: {value:.6f}")
        case "track":
            from mlops.experiment import parse_overrides
            from mlops.tracking import resolve_tracking_uri

            tracking_uri = resolve_tracking_uri(args.tracking_uri)
            overrides = parse_overrides(args.override)
            result = run_track(
                paths,
                tracking_uri=tracking_uri,
                experiment=args.experiment,
                run_name=args.run_name,
                overrides=overrides,
            )
            for name, value in result["metrics"].items():
                print(f"{name}: {value:.6f}")
            run = result["run"]
            print(f"mlflow run id: {run.run_id}")
            print(f"mlflow run url: {run.url}")
        case _:  # pragma: no cover - argparse rejects unknown commands first
            parser.error(f"unknown command: {args.command}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
