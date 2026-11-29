"""Профилирование обучения: измеряет, куда уходят время и память внутри шага
оптимизации, и пишет отчёты в ``profiling/``.

Профайлер нужен для диагностики, а не для продукта, поэтому модуль не входит
ни в ``dvc.yaml``, ни в стадию ``train``: его вызывают только подкоманда
``profile`` и отладочный запуск. Машина, на которой получены все числа,
работает на CPU (установлен ``torch 2.15.0+cpu``, CUDA недоступна), поэтому
любое напечатанное здесь время — это CPU-время. Код выбирает активности,
синхронизацию и источник памяти по реальному устройству, так что на машине с
GPU он заработает без правок.
"""

import contextlib
import ctypes
import math
import shutil
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, TypedDict

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, schedule

from mlops.config import Params
from mlops.data import load_csv
from mlops.diagnostics import find_non_finite_gradients
from mlops.model import ModelConfig, RegressionMLP, build_model

#: Окончание файлов трассы, которые пишет обработчик профайлера.
TRACE_SUFFIX = ".pt.trace.json"


class OperatorSummary(TypedDict):
    """Один оператор из сводки профайлера: имя, собственное время и его доля."""

    name: str
    self_cpu_s: float
    share: float


class LoopSummary(TypedDict):
    """Итог по всему циклу: суммарное время, число событий и самые горячие
    операторы."""

    total_cpu_s: float
    top: list[OperatorSummary]
    event_count: int


def resolve_device() -> torch.device:
    """Возвращает CUDA, если она доступна, иначе CPU.

    Ветка сохранена ради машин с видеокартой: на этой сборке PyTorch всегда
    возвращается CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def profiler_activities() -> list[ProfilerActivity]:
    """Возвращает список активностей профайлера для текущего устройства.

    CUDA запрашивается только когда она действительно есть: на CPU-сборке
    такой запрос падает при входе в профайлер.
    """
    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    return activities


def synchronize(device: torch.device) -> None:
    """Дожидается, пока устройство закончит всю поставленную работу.

    На CPU это пустая операция. На CUDA она обязательна перед остановкой
    таймера: ядра запускаются асинхронно, и без ожидания секундомер измерит
    только отправку задания, а не саму работу.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _trace_handler(trace_dir: Path, prefix: str = "trace") -> Callable[[profile], None]:
    """Готовит обработчик, который сохраняет трассу в формате Chrome.

    Стандартный ``tensorboard_trace_handler`` тянет пакет ``tensorboard``,
    которого в зависимостях нет, а пишет он ровно такой же файл
    ``<name>.pt.trace.json``. Счётчик в имени не даёт запускам перезаписать
    друг друга, а :func:`export_trace` потом берёт самый свежий файл.
    """
    trace_dir.mkdir(parents=True, exist_ok=True)
    counter = {"value": 0}

    def handler(prof: profile) -> None:
        name = f"{prefix}-{counter['value']}{TRACE_SUFFIX}"
        counter["value"] += 1
        prof.export_chrome_trace(str(trace_dir / name))

    return handler


def profiler_schedule(
    wait: int,
    warmup: int,
    active: int,
    repeat: int,
    trace_dir: Path | None = None,
) -> profile:
    """Возвращает профайлер, который включается по расписанию.

    Расписание и есть то, что делает профилирование длинного цикла дешёвым.
    ``wait`` — шаги, которые не записываются вовсе: цикл успевает выйти на
    рабочий режим. ``warmup`` — шаги, на которых профайлер уже работает, но
    результат выбрасывается: первый записанный шаг платит разовую цену
    настройки и исказил бы таблицу. ``active`` — шаги, которые попадают в
    отчёт. ``repeat`` — сколько раз повторяется вся тройка; ноль означает
    «до конца цикла». Меньше шагов, чем ``wait + warmup + active``, оставит
    трассу пустой.
    """
    directory = Path("profiling") / "traces" if trace_dir is None else trace_dir
    return profile(
        activities=profiler_activities(),
        schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
        on_trace_ready=_trace_handler(directory),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    )


class _ProcessMemoryCounters(ctypes.Structure):
    """Структура ``PROCESS_MEMORY_COUNTERS_EX`` из Windows API."""

    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _windows_peak_working_set_mb() -> float | None:
    """Возвращает пиковую память процесса в мегабайтах или ``None``.

    ``restype`` и ``argtypes`` заданы явно: ``GetCurrentProcess`` возвращает
    псевдодескриптор ``-1``, который с типом по умолчанию обрезается до 32
    бит, и следующий вызов завершается с ошибкой ``ERROR_INVALID_HANDLE``.
    Без объявленных прототипов функция не падает, а молча отдаёт ноль.
    """
    try:
        windll = ctypes.windll  # type: ignore[attr-defined]
    except AttributeError:  # pragma: no cover - only on non-Windows interpreters
        return None

    kernel32 = windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = windll.psapi
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(
        handle,
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:  # pragma: no cover - the call cannot fail for our own handle
        return None
    return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)


def _proc_status_peak_mb() -> float | None:
    """Возвращает пиковую резидентную память из ``/proc``, если он есть."""
    status = Path("/proc/self/status")
    if not status.exists():  # pragma: no cover - Windows is the target here
        return None
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            kib = float(line.split()[1])
            return kib / 1024.0
    return None  # pragma: no cover - VmHWM is always present on Linux


def peak_memory_mb(device: torch.device | None = None) -> tuple[float, str]:
    """Возвращает пару «пиковая память процесса в мегабайтах» и «откуда она
    взята».

    На CUDA берётся ``torch.cuda.max_memory_allocated()`` — сколько байт
    видеопамяти реально получили тензоры. На CPU — пиковая резидентная память
    процесса из системного API. Если узнать не удалось, возвращается ноль и
    честное указание источника, а не правдоподобная константа.
    """
    resolved = resolve_device() if device is None else device
    if resolved.type == "cuda":
        return float(torch.cuda.max_memory_allocated(resolved)) / (1024.0 * 1024.0), (
            "cuda.max_memory_allocated"
        )

    windows = _windows_peak_working_set_mb()
    if windows is not None:
        return windows, "process PeakWorkingSetSize"
    linux = _proc_status_peak_mb()
    if linux is not None:  # pragma: no cover - Windows is the target here
        return linux, "/proc/self/status VmHWM"
    return 0.0, "unavailable"


def _build_components(
    train_path: Path,
    params: Params,
    device: torch.device,
) -> tuple[RegressionMLP, torch.optim.Adam, nn.MSELoss, torch.Tensor, torch.Tensor]:
    """Собирает модель, оптимизатор и функцию потерь ровно так же, как
    ``mlops.train``.

    Сеть строится из тех же параметров из ``params.yaml``, оптимизатор — тот
    же ``Adam`` с тем же шагом и регуляризацией, потеря — та же ``MSELoss``.
    Иначе профайлер мерил бы другую программу, а не ту, что идёт в пайплайне.
    """
    dataset = load_csv(train_path)
    features = torch.tensor(dataset.features, dtype=torch.float32, device=device)
    targets = torch.tensor(dataset.targets, dtype=torch.float32, device=device)
    targets = targets.reshape(-1, 1)

    config = ModelConfig(
        n_features=dataset.n_features,
        hidden_sizes=tuple(int(size) for size in params["hidden_sizes"]),
    )
    model = build_model(config, params["seed"]).to(device)
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    return model, optimiser, nn.MSELoss(), features, targets


def _batch_order(n_rows: int, seed: int) -> list[int]:
    """Возвращает воспроизводимый порядок обхода строк."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(n_rows, generator=generator).tolist()


def _batch(
    features: torch.Tensor,
    targets: torch.Tensor,
    order: list[int],
    step: int,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Возвращает мини-батч для шага с номером ``step``."""
    size = max(1, min(batch_size, len(order)))
    start = (step * size) % len(order)
    picked = order[start : start + size]
    if len(picked) < size:  # wrap around the end of the epoch
        picked = picked + order[: size - len(picked)]
    rows = torch.tensor(picked, dtype=torch.long, device=features.device)
    return features[rows], targets[rows]


def optimisation_step(
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    loss_fn: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """Делает один шаг обучения: обнуление, прямой проход, потеря, обратный
    проход и обновление весов."""
    optimiser.zero_grad(set_to_none=True)
    loss = loss_fn(model(features), targets)
    loss.backward()
    optimiser.step()
    return float(loss.detach())


def _ensure_trace(trace_dir: Path, prof: profile) -> str:
    """Возвращает путь к трассе и сохраняет её, если расписание не успело.

    Обработчик срабатывает только на полном цикле расписания, поэтому прогон
    короче ``wait + warmup + active`` оставил бы каталог пустым. Тогда трасса
    пишется сразу, с тем же окончанием файла, чтобы её потом нашла
    :func:`export_trace`.
    """
    traces = sorted(trace_dir.glob(f"*{TRACE_SUFFIX}"))
    if traces:
        return str(traces[-1])
    fallback = trace_dir / f"trace-fallback{TRACE_SUFFIX}"
    prof.export_chrome_trace(str(fallback))
    return str(fallback)


def profile_training_step(
    train_path: Path,
    params: Params,
    steps: int = 20,
    *,
    wait: int = 2,
    warmup: int = 2,
    active: int = 6,
    repeat: int = 1,
    trace_dir: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Прогоняет ``steps`` настоящих шагов обучения на данных из ``train.csv``
    и возвращает таблицы профайлера, пиковую память, нормы градиентов и путь
    к трассе.

    Каждая итерация обязана вызвать ``prof.step()``: именно этот вызов двигает
    расписание. Без него профайлер не запишет ничего, и трасса останется
    пустой.
    """
    resolved = resolve_device() if device is None else device
    directory = Path("profiling") / "traces" if trace_dir is None else trace_dir
    model, optimiser, loss_fn, features, targets = _build_components(
        train_path, params, resolved
    )
    order = _batch_order(len(targets), params["seed"])
    batch_size = int(params["batch_size"])

    profiler = profiler_schedule(wait, warmup, active, repeat, trace_dir=directory)
    with profiler as prof:
        for step in range(steps):
            batch_features, batch_targets = _batch(
                features, targets, order, step, batch_size
            )
            optimisation_step(model, optimiser, loss_fn, batch_features, batch_targets)
            prof.step()

    averages = prof.key_averages()
    norms = gradient_norms(model)
    peak, source = peak_memory_mb(resolved)
    return {
        "cpu_table": averages.table(sort_by="cpu_time_total", row_limit=20),
        "sorted_by_self_cpu": averages.table(
            sort_by="self_cpu_time_total", row_limit=20
        ),
        "memory_table": averages.table(sort_by="self_cpu_memory_usage", row_limit=20),
        "cpu_memory_table": averages.table(sort_by="cpu_memory_usage", row_limit=20),
        "trace_path": _ensure_trace(directory, prof),
        "peak_memory_mb": peak,
        "peak_memory_source": source,
        "gradient_norms": norms,
        "non_finite_gradients": find_non_finite_gradients(model),
        "device": str(resolved),
        "steps": steps,
    }


def profile_memory(
    train_path: Path,
    params: Params,
    steps: int = 5,
    *,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Повторяет тот же цикл с учётом памяти и без расписания.

    Расписание выбросило бы первые шаги, а самые крупные аллокации как раз и
    приходятся на первый обратный проход. Поэтому здесь записывается всё, а в
    отчёт идёт ``self_cpu_memory_usage`` — байты, которые оператор выделил сам,
    а не его дочерние операции.
    """
    resolved = resolve_device() if device is None else device
    model, optimiser, loss_fn, features, targets = _build_components(
        train_path, params, resolved
    )
    order = _batch_order(len(targets), params["seed"])
    batch_size = int(params["batch_size"])

    with profile(
        activities=profiler_activities(),
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as prof:
        for step in range(steps):
            batch_features, batch_targets = _batch(
                features, targets, order, step, batch_size
            )
            optimisation_step(model, optimiser, loss_fn, batch_features, batch_targets)

    averages = prof.key_averages()
    peak, source = peak_memory_mb(resolved)
    return {
        "memory_table": averages.table(sort_by="self_cpu_memory_usage", row_limit=20),
        "event_count": len(averages),
        "steps": steps,
        "peak_memory_mb": peak,
        "peak_memory_source": source,
        "device": str(resolved),
    }


def plain_training_loop(
    train_path: Path,
    params: Params,
    steps: int = 40,
    *,
    device: torch.device | None = None,
) -> None:
    """Выполняет ``steps`` шагов обучения без профайлера.

    Это опорный замер бенчмарка: та же сборка модели, те же батчи и те же
    операции, что в :func:`profile_training_step`, поэтому время вокруг этой
    функции можно честно сравнивать с тем, что насчитал профайлер.
    """
    resolved = resolve_device() if device is None else device
    model, optimiser, loss_fn, features, targets = _build_components(
        train_path, params, resolved
    )
    order = _batch_order(len(targets), params["seed"])
    batch_size = int(params["batch_size"])
    for step in range(steps):
        batch_features, batch_targets = _batch(
            features, targets, order, step, batch_size
        )
        optimisation_step(model, optimiser, loss_fn, batch_features, batch_targets)


def profile_loop_summary(
    train_path: Path,
    params: Params,
    steps: int = 40,
    *,
    top: int = 3,
    device: torch.device | None = None,
) -> LoopSummary:
    """Профилирует :func:`plain_training_loop` и сводит события в короткий
    отчёт.

    ``total_cpu_s`` — сумма собственного времени всех событий, то есть
    ближайший аналог времени, проведённого в цикле; ``top`` — самые горячие
    операторы с их долями; ``event_count`` — сколько всего событий записано.
    """
    resolved = resolve_device() if device is None else device
    model, optimiser, loss_fn, features, targets = _build_components(
        train_path, params, resolved
    )
    order = _batch_order(len(targets), params["seed"])
    batch_size = int(params["batch_size"])

    with profile(
        activities=profiler_activities(),
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for step in range(steps):
            batch_features, batch_targets = _batch(
                features, targets, order, step, batch_size
            )
            optimisation_step(model, optimiser, loss_fn, batch_features, batch_targets)

    averages = prof.key_averages()
    rows: list[OperatorSummary] = sorted(
        (
            {
                "name": str(event.key),
                "self_cpu_s": float(event.self_cpu_time_total) / 1_000_000.0,
                "share": 0.0,
            }
            for event in averages
        ),
        key=lambda row: row["self_cpu_s"],
        reverse=True,
    )
    total = sum(row["self_cpu_s"] for row in rows)
    for row in rows:
        row["share"] = 0.0 if total == 0.0 else row["self_cpu_s"] / total
    return {"total_cpu_s": total, "top": rows[:top], "event_count": len(rows)}


def gradient_norms(model: nn.Module) -> dict[str, float]:
    """Считает L2-норму градиента для каждого параметра и общую норму.

    Вызывается сразу после ``loss.backward()``. Норма считается вручную, а не
    через ``clip_grad_norm_``: отсечение изменило бы градиенты, которые эта
    функция должна всего лишь прочитать. Параметры без градиента
    пропускаются, ключ ``total`` — норма всех градиентов вместе.
    """
    norms: dict[str, float] = {}
    squared_total = 0.0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = float(parameter.grad.detach().norm(2).item())
        norms[name] = value
        squared_total += value * value
    norms["total"] = math.sqrt(squared_total)
    return norms


@contextlib.contextmanager
def detect_anomaly_enabled() -> Generator[None]:
    """Включает ``torch.autograd.set_detect_anomaly`` на время блока.

    Это режим только для отладки: проверка каждой операции обратного прохода
    примерно вдвое его замедляет, поэтому в стадиях DVC её быть не должно.
    Прежнее значение возвращается на выходе, даже если внутри было исключение,
    так что глобальный флаг не останется включённым.
    """
    previous = torch.is_anomaly_enabled()
    torch.autograd.set_detect_anomaly(True)
    try:
        yield
    finally:
        torch.autograd.set_detect_anomaly(previous)


def export_trace(trace_dir: Path, output: Path) -> Path:
    """Копирует самую свежую трассу из ``trace_dir`` в постоянный путь.

    Обработчик добавляет к имени счётчик, поэтому имя файла меняется от
    запуска к запуску и ссылаться на него в документации нельзя. Копия по
    фиксированному пути ``profiling/trace.json`` решает эту проблему. Формат
    файла — Chrome trace, его открывают в ``chrome://tracing`` или в Perfetto.
    """
    traces = sorted(
        trace_dir.glob(f"*{TRACE_SUFFIX}"),
        key=lambda path: path.stat().st_mtime,
    )
    if not traces:
        raise FileNotFoundError(f"no *{TRACE_SUFFIX} file found in {trace_dir}")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(traces[-1], output)
    return output
