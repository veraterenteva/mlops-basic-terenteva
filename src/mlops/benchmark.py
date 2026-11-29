"""Сравнение обычного секундомера и профайлера на одном и том же цикле.

Секундомер вокруг цикла даёт одно число и не говорит, на что ушло время;
профайлер говорит, но сам стоит денег. На маленькой модели цикл под профайлером
оказывается в десятки раз медленнее, а собственное CPU-время записанных
операторов превышает время обычного прогона. Это нормальное следствие того,
что каждая операция проходит через обработчики профайлера, и это же причина,
по которой профилирование включают для диагностики, а не держат постоянно.

Оба замера идут через :func:`mlops.profiling.plain_training_loop` с одинаковым
числом шагов и батчей, поэтому сравнение честное. На машине с GPU секундомер
ещё и нужно оборачивать в :func:`mlops.profiling.synchronize`.
"""

import argparse
import time
from pathlib import Path
from typing import TypedDict

from mlops.config import Params, Paths
from mlops.profiling import (
    plain_training_loop,
    profile_loop_summary,
    resolve_device,
    synchronize,
)


class OperatorRow(TypedDict):
    """Одна строка в разборе по операторам."""

    name: str
    self_cpu_s: float
    share: float


class BenchmarkResult(TypedDict):
    """Всё, что измерил :func:`benchmark`, в одном словаре."""

    steps: int
    device: str
    wall_clock_s: float
    profiled_wall_clock_s: float
    profiler_total_cpu_s: float
    overhead_ratio: float
    top: list[OperatorRow]
    event_count: int


def benchmark(
    train_path: Path,
    params: Params,
    steps: int = 40,
    warmup_steps: int = 3,
) -> BenchmarkResult:
    """Измеряет один и тот же цикл секундомером и профайлером.

    Сначала выполняются два прогрева, время которых выбрасывается: один без
    профайлера и один с ним. Первый прямой проход в свежем процессе платит за
    загрузку ядер, рост аллокатора и запуск пула потоков, а первый вход в
    ``torch.profiler`` — за разовую инициализацию, которая на Windows заметно
    больше всей работы такой маленькой модели. Без прогревов второй замер
    всегда выглядит дешевле первого, и это артефакт, а не результат.
    """
    device = resolve_device()

    # Прогрев: все разовые расходы оплачиваются до начала замеров.
    plain_training_loop(train_path, params, steps=warmup_steps, device=device)
    synchronize(device)
    profile_loop_summary(train_path, params, steps=warmup_steps, device=device)
    synchronize(device)

    started = time.perf_counter()
    plain_training_loop(train_path, params, steps=steps, device=device)
    synchronize(device)
    wall_clock_s = time.perf_counter() - started

    started = time.perf_counter()
    summary = profile_loop_summary(train_path, params, steps=steps, device=device)
    synchronize(device)
    profiled_wall_clock_s = time.perf_counter() - started

    total = summary["total_cpu_s"]
    ratio = float("inf") if wall_clock_s <= 0.0 else total / wall_clock_s
    top: list[OperatorRow] = [
        {
            "name": row["name"],
            "self_cpu_s": row["self_cpu_s"],
            "share": row["share"],
        }
        for row in summary["top"]
    ]
    return {
        "steps": steps,
        "device": str(device),
        "wall_clock_s": wall_clock_s,
        "profiled_wall_clock_s": profiled_wall_clock_s,
        "profiler_total_cpu_s": total,
        "overhead_ratio": ratio,
        "top": top,
        "event_count": summary["event_count"],
    }


def print_report(result: BenchmarkResult) -> None:
    """Печатает таблицу сравнения и три самых горячих оператора."""
    wall = result["wall_clock_s"]
    profiled_wall = result["profiled_wall_clock_s"]
    total = result["profiler_total_cpu_s"]
    ratio = result["overhead_ratio"]
    instrument_ratio = 0.0 if wall <= 0.0 else profiled_wall / wall

    print(f"device: {result['device']}, steps: {result['steps']}")
    header = f"{'metric':<28} {'seconds':>12}"
    print(header)
    print("-" * len(header))
    print(f"{'wall_clock_s':<28} {wall:>12.6f}")
    print(f"{'profiled_wall_clock_s':<28} {profiled_wall:>12.6f}")
    print(f"{'profiler_total_cpu_s':<28} {total:>12.6f}")
    print(f"{'instrumentation_x':<28} {instrument_ratio:>12.3f}")
    print(f"{'profiler_vs_wall_x':<28} {ratio:>12.3f}")
    print()
    print(f"top operators by self CPU time (of {result['event_count']} events):")
    print(f"{'operator':<28} {'self_cpu_s':>12} {'share':>8}")
    print("-" * 50)
    for row in result["top"]:
        name = row["name"]
        if len(name) > 27:
            name = name[:24] + "..."
        print(f"{name:<28} {row['self_cpu_s']:>12.6f} {row['share']:>7.1%}")
    print()
    print(
        "wall_clock_s          = time.perf_counter around the unprofiled loop "
        "(warm-up discarded)"
    )
    print(
        "profiled_wall_clock_s = the same loop with torch.profiler attached; "
        "instrumentation_x > 1 is its cost"
    )
    print(
        "profiler_total_cpu_s  = sum of the profiler's own self CPU times, i.e. "
        "only the operators it attributed"
    )
    print(
        "profiler_vs_wall_x    = profiler_total_cpu_s / wall_clock_s; > 1 means "
        "instrumentation cost exceeds the measured work"
    )
    print(
        "This is expected and is why profiling is a diagnostic, not a production "
        "setting."
    )


def build_parser() -> argparse.ArgumentParser:
    """Создаёт разбор аргументов командной строки бенчмарка."""
    parser = argparse.ArgumentParser(
        prog="mlops.benchmark",
        description="compare time.perf_counter with torch.profiler on one loop",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="pipeline working directory (default: current directory)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=40,
        help="optimisation steps per measurement (default: 40)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа ``python -m mlops.benchmark``."""
    from mlops.config import load_params

    args = build_parser().parse_args(argv)
    paths = Paths(root=args.root)
    if not paths.train.exists():
        raise FileNotFoundError(
            f"train split not found: {paths.train} "
            "(run `uv run python -m mlops.cli prepare` first)"
        )
    params = load_params(paths.params)
    print_report(benchmark(paths.train, params, steps=args.steps))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
