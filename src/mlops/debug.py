"""Отладочная точка входа: короткий прогон с проверками, который не трогает
файлы пайплайна.

Отдельный раннер нужен потому, что уменьшать число эпох и размер батча прямо
в ``mlops.train`` нельзя: от этих чисел зависят все артефакты пайплайна, и
правку пришлось бы отменять перед каждым ``dvc repro``. Здесь ``params.yaml``
только читается, а модель и метрики пишутся в ``profiling/debug/``, поэтому
``data/model.pt`` и ``dvc status`` остаются нетронутыми.

Включён ``torch.autograd.set_detect_anomaly``: он проверяет каждую операцию
обратного прохода и называет ту, что дала NaN, но замедляет проход примерно
вдвое, поэтому в продуктовой стадии его нет. Точка останова вызывается
встроенным ``breakpoint()``, а не ``pdb.set_trace()``: с переменной
окружения ``PYTHONBREAKPOINT=0`` он превращается в пустую операцию, и тот же
модуль отрабатывает в автоматическом прогоне, не ожидая ввода.
"""

import argparse
import json
from pathlib import Path

from mlops.config import Params, Paths, load_params
from mlops.evaluate import evaluate_model
from mlops.profiling import detect_anomaly_enabled
from mlops.train import train_model

#: Значения по умолчанию для отладочного прогона: хватает на пару секунд.
DEBUG_EPOCHS = 5
DEBUG_BATCH_SIZE = 8


def debug_params(params: Params, epochs: int | None, batch_size: int | None) -> Params:
    """Подставляет в параметры отладочные число эпох и размер батча.

    Меняются только две величины, от которых зависит длина прогона. Сид,
    архитектура, шаг обучения и регуляризация остаются как в пайплайне,
    поэтому отладка идёт по тому же коду и сходится так же, только быстрее.
    """
    return {
        **params,
        "epochs": DEBUG_EPOCHS if epochs is None else epochs,
        "batch_size": DEBUG_BATCH_SIZE if batch_size is None else batch_size,
    }


def run_debug(
    paths: Paths,
    epochs: int | None = None,
    batch_size: int | None = None,
    stop_at_breakpoint: bool = False,
) -> dict:
    """Учит модель несколько эпох с проверкой на аномалии и считает метрики.

    Все результаты пишутся в ``<root>/profiling/debug/``: ``model.pt``,
    ``history.json``, ``history.csv``, ``metrics.json`` и ``predictions.csv``.
    Файлы пайплайна в ``data/`` только читаются.
    """
    if not paths.train.exists():
        raise FileNotFoundError(
            f"train split not found: {paths.train} "
            "(run `uv run python -m mlops.cli prepare` first)"
        )

    params = debug_params(load_params(paths.params), epochs, batch_size)
    scratch = paths.root / "profiling" / "debug"
    scratch.mkdir(parents=True, exist_ok=True)
    model_path = scratch / "model.pt"
    metrics_path = scratch / "metrics.json"

    print(f"debug params: epochs={params['epochs']} batch_size={params['batch_size']}")
    print("anomaly detection: on (debug only, roughly 2x slower backward)")
    print(f"artefacts under: {scratch}")

    if stop_at_breakpoint:
        # С ``PYTHONBREAKPOINT=0`` это пустая операция — ради этого и взят
        # встроенный ``breakpoint()``, а не ``pdb.set_trace()``.
        breakpoint()  # noqa: T100 - the point of the --breakpoint flag

    with detect_anomaly_enabled():
        history = train_model(paths.train, model_path, params)

    for record in history["epochs"]:
        print(
            f"epoch {int(record['epoch']):>2} "
            f"train_loss={record['train_loss']:.6f} "
            f"val_loss={record['val_loss']:.6f} "
            f"r2={record['r2']:.6f}"
        )

    metrics = evaluate_model(paths.test, model_path, metrics_path)
    print("final metrics: " + json.dumps({k: round(v, 6) for k, v in metrics.items()}))
    return {"history": history, "metrics": metrics, "scratch": str(scratch)}


def build_parser() -> argparse.ArgumentParser:
    """Создаёт собственный разбор аргументов отладчика, не трогая основной CLI."""
    parser = argparse.ArgumentParser(
        prog="mlops.debug",
        description="short instrumented training run for debugging autograd",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="pipeline working directory (default: current directory)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"override the debug epoch count (default: {DEBUG_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"override the debug batch size (default: {DEBUG_BATCH_SIZE})",
    )
    parser.add_argument(
        "--breakpoint",
        action="store_true",
        help=(
            "drop into breakpoint() before training; respect PYTHONBREAKPOINT=0 "
            "to disable it without editing the command"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа ``python -m mlops.debug``."""
    args = build_parser().parse_args(argv)
    run_debug(
        Paths(root=args.root),
        epochs=args.epochs,
        batch_size=args.batch_size,
        stop_at_breakpoint=args.breakpoint,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
