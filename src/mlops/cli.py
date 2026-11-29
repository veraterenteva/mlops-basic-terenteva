"""Командная строка для всех стадий пайплайна.

Каждая стадия DVC вызывает одну и ту же точку входа со своей подкомандой,
поэтому тесты проходят пайплайн так же, как пользователь.

``generate``, ``prepare``, ``train``, ``evaluate`` и ``all`` — это стадии DVC,
и MLflow им не нужен. ``track`` — надстройка: она прогоняет те же четыре
стадии и затем записывает результат в MLflow. MLflow импортируется лениво
внутри этой ветки, так что обычная стадия не платит за импорт и не требует
запущенного сервера.

``profile`` — диагностическая команда и стадией DVC не является: она пишет в
``profiling/``, который исключён из git, и иначе добавляла бы минуту
инструментирования к каждому ``dvc repro`` без пользы для модели.
"""

import argparse
import json
from pathlib import Path

from mlops.config import DEFAULT_PARAMS, Paths, load_params
from mlops.data import DatasetStats, load_stats, prepare_dataset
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
    subparsers.add_parser("stats", help="print the dataset summary from stats.json")

    all_stages = subparsers.add_parser("all", help="run every stage in order")
    all_stages.add_argument(
        "--test-size",
        type=float,
        default=None,
        help="override test_size from params.yaml",
    )

    profile_cmd = subparsers.add_parser(
        "profile",
        help="profile a short training loop with torch.profiler (diagnostic)",
    )
    profile_cmd.add_argument(
        "--steps",
        type=int,
        default=20,
        help="number of profiled optimisation steps (default: 20)",
    )
    profile_cmd.add_argument(
        "--output-dir",
        type=Path,
        default=Path("profiling"),
        help="directory for the trace and the tables (default: profiling)",
    )
    profile_cmd.add_argument(
        "--check-nan",
        action="store_true",
        help="report parameters with NaN/Inf gradients after the last backward",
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


def _format_value(value: object) -> str:
    """Печатает одно число для консольной таблицы."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def print_stats(stats: DatasetStats) -> None:
    """Печатает ``stats.json`` компактной выровненной таблицей.

    Первой строки хватает, чтобы отличить дымовой тест от настоящего запуска.
    Ниже в том же виде идёт разбивка по признакам: так вывод читается в узком
    терминале.
    """
    print(
        f"rows={_format_value(stats.get('n_rows'))} "
        f"features={_format_value(stats.get('n_features'))} "
        f"duplicates={_format_value(stats.get('n_duplicates'))} "
        f"missing={_format_value(stats.get('n_missing'))} "
        f"target_mean={_format_value(stats.get('target_mean'))} "
        f"target_std={_format_value(stats.get('target_std'))}"
    )

    per_feature = stats["per_feature"]
    if not per_feature:
        return

    header = f"{'feature':<10} {'mean':>12} {'std':>12} {'min':>12} {'max':>12}"
    print(header)
    print("-" * len(header))
    for column in per_feature:
        print(
            f"{column['name']:<10} "
            f"{_format_value(column['mean']):>12} "
            f"{_format_value(column['std']):>12} "
            f"{_format_value(column['min']):>12} "
            f"{_format_value(column['max']):>12}"
        )


def run_stats(paths: Paths) -> DatasetStats:
    """Читает и печатает ``data/stats.json``, записанный стадией prepare."""
    stats = load_stats(paths.stats)
    print_stats(stats)
    return stats


#: Plain-language explanation of ``torch.profiler.schedule``.
SCHEDULE_EXPLANATION = """\
profiler schedule: wait=2 warmup=2 active=6 repeat=1
  wait   = 2  steps are not recorded at all, the loop reaches its steady state
  warmup = 2  the profiler is running but its results are thrown away, because
              the first instrumented step pays a one-off setup cost
  active = 6  only these steps are exported; they are the numbers below
  repeat = 1  the wait/warmup/active cycle runs once, then profiling stops
  Profiling fewer than wait+warmup+active steps would leave the trace empty."""


def run_profile(
    paths: Paths,
    steps: int = 20,
    output_dir: Path | None = None,
    check_nan: bool = False,
    wait: int = 2,
    warmup: int = 2,
    active: int = 6,
    repeat: int = 1,
) -> dict:
    """Профилирует настоящий цикл обучения и пишет отчёты в ``profiling/``.

    Нужен готовый ``data/train.csv`` от стадии prepare. Он именно требуется, а
    не генерируется на месте: на данных, которых пайплайн не производил,
    профайлер измерил бы другую программу.
    """
    from mlops.profiling import (
        export_trace,
        profile_memory,
        profile_training_step,
        resolve_device,
        synchronize,
    )

    if not paths.train.exists():
        raise FileNotFoundError(
            f"train split not found: {paths.train} "
            "(run `uv run python -m mlops.cli prepare` first)"
        )

    params = load_params(paths.params)
    directory = Path("profiling") if output_dir is None else output_dir
    directory.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    synchronize(device)

    print(f"device: {device.type} (CUDA available: {torch_cuda_available()})")
    print(SCHEDULE_EXPLANATION)
    print()

    result = profile_training_step(
        paths.train,
        params,
        steps=steps,
        wait=wait,
        warmup=warmup,
        active=active,
        repeat=repeat,
        trace_dir=directory / "traces",
        device=device,
    )

    memory = profile_memory(paths.train, params, steps=max(3, min(steps, 10)))
    trace_path = export_trace(directory / "traces", directory / "trace.json")

    cpu_table = str(result["sorted_by_self_cpu"])
    memory_table = str(result["memory_table"])
    (directory / "cpu_table.txt").write_text(cpu_table, encoding="utf-8")
    (directory / "memory_table.txt").write_text(memory_table, encoding="utf-8")
    (directory / "gradient_norms.json").write_text(
        json.dumps(result["gradient_norms"], indent=2),
        encoding="utf-8",
    )

    print("top operators by self CPU time (self_cpu_time_total)")
    print(cpu_table)
    print()
    print("memory, per-operator (self_cpu_memory_usage)")
    print(memory_table)
    print()
    print("gradient norms after the last backward (L2 per parameter)")
    print(json.dumps(gradient_norms_of(result), indent=2))
    print()
    print(
        f"peak memory: {result['peak_memory_mb']:.2f} MB "
        f"({result['peak_memory_source']})"
    )
    print(f"memory profiler events: {memory['event_count']}")
    print(f"trace: {trace_path}")
    if check_nan:
        broken = result["non_finite_gradients"]
        if broken:
            print(f"non-finite gradients: {', '.join(broken)}")
        else:
            print("non-finite gradients: none (no NaN/Inf in any gradient)")

    return {
        "cpu_table": cpu_table,
        "memory_table": memory_table,
        "gradient_norms": result["gradient_norms"],
        "non_finite_gradients": result["non_finite_gradients"],
        "peak_memory_mb": result["peak_memory_mb"],
        "trace_path": trace_path,
    }


def gradient_norms_of(result: dict) -> dict[str, float]:
    """Достаёт нормы градиентов из результата замера обычными числами."""
    raw = result["gradient_norms"]
    return {str(name): float(value) for name, value in raw.items()}


def torch_cuda_available() -> bool:
    """Сообщает, доступна ли CUDA, не импортируя torch на уровне модуля."""
    import torch

    return torch.cuda.is_available()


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
        case "stats":
            run_stats(paths)
        case "profile":
            run_profile(
                paths,
                steps=args.steps,
                output_dir=args.output_dir,
                check_nan=args.check_nan,
            )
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
