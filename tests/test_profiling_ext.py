"""Тесты профайлера, диагностики градиентов, отладочного запуска и бенчмарка.

Проверяется, что устройство определяется честно, что расписание даёт
контекстный менеджер, что нормы градиентов считаются по всем параметрам, что
NaN в градиенте находится, что флаг проверки на аномалии восстанавливается
даже при исключении и что трасса копируется под постоянным именем.
"""

import json
import math
from pathlib import Path

import pytest
import torch

from mlops.config import DEFAULT_PARAMS, Params
from mlops.diagnostics import find_non_finite_gradients
from mlops.profiling import (
    TRACE_SUFFIX,
    detect_anomaly_enabled,
    export_trace,
    gradient_norms,
    peak_memory_mb,
    profile_training_step,
    profiler_activities,
    profiler_schedule,
    resolve_device,
    synchronize,
)

# Выбор устройства: проверка честной формулировки «эта машина на CPU».


@pytest.mark.unit
def test_resolve_device_returns_torch_device() -> None:
    device = resolve_device()
    assert isinstance(device, torch.device)
    assert device.type in {"cpu", "cuda"}


@pytest.mark.unit
def test_resolve_device_is_cpu_without_cuda() -> None:
    if torch.cuda.is_available():  # pragma: no cover - no GPU on this machine
        assert resolve_device().type == "cuda"
    else:
        assert resolve_device() == torch.device("cpu")


@pytest.mark.unit
def test_profiler_activities_are_cpu_only_without_cuda() -> None:
    activities = profiler_activities()
    names = {activity.name for activity in activities}
    assert "CPU" in names
    # Запрос CUDA на CPU-сборке падает при входе в профайлер, поэтому список
    # активностей обязан совпадать с устройством.
    assert ("CUDA" in names) is torch.cuda.is_available()


@pytest.mark.unit
def test_synchronize_is_a_noop_on_cpu() -> None:
    assert synchronize(torch.device("cpu")) is None


# Расписание: вызывающему коду достаточно, чтобы объект работал через ``with``.


@pytest.mark.unit
def test_profiler_schedule_is_a_context_manager(tmp_path: Path) -> None:
    profiler = profiler_schedule(0, 0, 1, 1, trace_dir=tmp_path)
    assert hasattr(profiler, "__enter__") and hasattr(profiler, "__exit__")
    with profiler as active:
        assert active is not None


# Нормы градиентов: все параметры, конечные числа и согласованная общая норма.


@pytest.mark.unit
def test_gradient_norms_cover_every_parameter(trained_model) -> None:
    features = torch.zeros(4, trained_model.config.n_features)
    targets = torch.zeros(4, 1)
    loss = torch.nn.MSELoss()(trained_model(features), targets)
    loss.backward()

    norms = gradient_norms(trained_model)
    names = {name for name, _ in trained_model.named_parameters()}
    assert set(norms) == names | {"total"}
    assert math.isfinite(norms["total"])
    assert norms["total"] > 0.0
    for name in names:
        assert math.isfinite(norms[name])
        assert norms[name] > 0.0

    # Общая норма — это L2-норма всех градиентов вместе, поэтому она не может
    # быть меньше нормы любого отдельного параметра.
    assert norms["total"] >= max(norms[name] for name in names) - 1e-6


@pytest.mark.unit
def test_gradient_norms_skips_parameters_without_grad(trained_model) -> None:
    for parameter in trained_model.parameters():
        parameter.grad = None
    assert gradient_norms(trained_model) == {"total": 0.0}


# Поиск NaN: здоровый случай в пайплайне, испорченный — в тесте.


@pytest.mark.unit
def test_find_non_finite_gradients_is_empty_when_healthy(trained_model) -> None:
    features = torch.zeros(4, trained_model.config.n_features)
    loss = torch.nn.MSELoss()(trained_model(features), torch.zeros(4, 1))
    loss.backward()
    assert find_non_finite_gradients(trained_model) == []


@pytest.mark.unit
def test_find_non_finite_gradients_detects_injected_nan(trained_model) -> None:
    # The poison is injected on purpose: this is the *demonstration* that the
    # detector fires. Multiplying the loss by NaN is exactly how a real
    # numerical blow-up reaches every gradient.
    features = torch.zeros(4, trained_model.config.n_features)
    loss = torch.nn.MSELoss()(trained_model(features), torch.zeros(4, 1))
    (loss * float("nan")).backward()

    broken = find_non_finite_gradients(trained_model)
    assert broken
    assert all(name in dict(trained_model.named_parameters()) for name in broken)


@pytest.mark.unit
def test_find_non_finite_gradients_detects_inf(trained_model) -> None:
    for parameter in trained_model.parameters():
        parameter.grad = torch.full_like(parameter, float("inf"))
    broken = find_non_finite_gradients(trained_model)
    assert len(broken) == len(list(trained_model.named_parameters()))


# Проверка на аномалии: прежнее значение возвращается даже при исключении.


@pytest.mark.unit
def test_detect_anomaly_enabled_toggles_and_restores() -> None:
    before = torch.is_anomaly_enabled()
    with detect_anomaly_enabled():
        assert torch.is_anomaly_enabled() is True
    assert torch.is_anomaly_enabled() is before


@pytest.mark.unit
def test_detect_anomaly_enabled_restores_after_exception() -> None:
    before = torch.is_anomaly_enabled()
    with pytest.raises(RuntimeError, match="boom"):
        with detect_anomaly_enabled():
            assert torch.is_anomaly_enabled() is True
            raise RuntimeError("boom")
    assert torch.is_anomaly_enabled() is before


# Выгрузка трассы: постоянное имя, на которое ссылается документация.


@pytest.mark.unit
def test_export_trace_copies_newest_trace(tmp_path: Path) -> None:
    traces = tmp_path / "traces"
    traces.mkdir()
    older = traces / f"trace-0{TRACE_SUFFIX}"
    newer = traces / f"trace-1{TRACE_SUFFIX}"
    older.write_text(json.dumps({"traceEvents": ["old"]}), encoding="utf-8")
    newer.write_text(json.dumps({"traceEvents": ["new"]}), encoding="utf-8")
    # ``sorted()`` сравнивает время изменения, поэтому оно выставляется явно:
    # на файловых системах с грубыми метками иначе не отличить новый файл.
    import os

    os.utime(older, (1_000_000, 1_000_000))
    os.utime(newer, (2_000_000, 2_000_000))

    output = export_trace(traces, tmp_path / "stable" / "trace.json")
    assert output.exists()
    assert json.loads(output.read_text(encoding="utf-8"))["traceEvents"] == ["new"]


@pytest.mark.unit
def test_export_trace_rejects_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no .* file found"):
        export_trace(tmp_path, tmp_path / "trace.json")


# Отчёт по памяти: либо число, либо честное «неизвестно», но не тихий ноль.


@pytest.mark.unit
def test_peak_memory_is_non_negative() -> None:
    megabytes, source = peak_memory_mb(torch.device("cpu"))
    assert megabytes >= 0.0
    assert isinstance(source, str) and source


# Сквозная проверка на наборе из двух строк: весь путь функции, но быстро.


@pytest.fixture
def tiny_train_csv(tmp_path: Path) -> tuple[Path, Params]:
    """Обучающая часть из двух строк и подходящие к ней параметры."""
    path = tmp_path / "train.csv"
    rows = ["f0,f1,f2,target", "0.1,0.2,0.3,1.0", "-0.1,-0.2,-0.3,-1.0"]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    params: Params = {
        **DEFAULT_PARAMS,
        "n_samples": 2,
        "hidden_sizes": [4],
        "epochs": 2,
        "batch_size": 2,
    }
    return path, params


@pytest.mark.integration
def test_profile_training_step_returns_tables_and_trace(
    tmp_path: Path,
    tiny_train_csv: tuple[Path, Params],
) -> None:
    train_path, params = tiny_train_csv
    result = profile_training_step(
        train_path,
        params,
        steps=3,
        wait=0,
        warmup=0,
        active=1,
        repeat=1,
        trace_dir=tmp_path / "traces",
    )

    for key in ("cpu_table", "sorted_by_self_cpu", "memory_table", "cpu_memory_table"):
        assert isinstance(result[key], str) and result[key].strip()
    assert Path(result["trace_path"]).exists()
    assert result["peak_memory_mb"] >= 0.0
    assert result["non_finite_gradients"] == []
    assert result["gradient_norms"]["total"] > 0.0
    assert result["device"] == str(resolve_device())


# Отладочный запуск и бенчмарк: обе точки входа проверяются по обещанному ими
# поведению, а не копией их кода.


@pytest.mark.unit
def test_debug_params_shrinks_the_run() -> None:
    from mlops.debug import DEBUG_BATCH_SIZE, DEBUG_EPOCHS, debug_params

    overridden = debug_params(DEFAULT_PARAMS, None, None)
    assert overridden["epochs"] == DEBUG_EPOCHS
    assert overridden["batch_size"] == DEBUG_BATCH_SIZE
    # Всё, что не отвечает за длину прогона, остаётся как в конфигурации.
    assert overridden["seed"] == DEFAULT_PARAMS["seed"]
    assert overridden["hidden_sizes"] == DEFAULT_PARAMS["hidden_sizes"]
    assert overridden["learning_rate"] == DEFAULT_PARAMS["learning_rate"]


@pytest.mark.unit
def test_debug_params_accepts_explicit_values() -> None:
    from mlops.debug import debug_params

    overridden = debug_params(DEFAULT_PARAMS, epochs=7, batch_size=4)
    assert overridden["epochs"] == 7
    assert overridden["batch_size"] == 4


@pytest.mark.integration
def test_run_debug_trains_with_anomaly_detection(pipeline_root: Path) -> None:
    from mlops.cli import run_generate, run_prepare
    from mlops.config import Paths
    from mlops.debug import run_debug

    paths = Paths(root=pipeline_root)
    run_generate(paths)
    run_prepare(paths)

    before = torch.is_anomaly_enabled()
    result = run_debug(paths, epochs=2, batch_size=8)

    assert torch.is_anomaly_enabled() is before
    assert len(result["history"]["epochs"]) == 2
    # Отладочный прогон не должен перезаписывать артефакты пайплайна.
    assert not paths.model.exists()
    assert Path(result["scratch"]).joinpath("model.pt").exists()
    assert set(result["metrics"]) == {"mse", "rmse", "mae", "r2"}


@pytest.mark.unit
def test_benchmark_reports_both_measurements(
    tmp_path: Path,
    tiny_train_csv: tuple[Path, Params],
) -> None:
    from mlops.benchmark import benchmark

    train_path, params = tiny_train_csv
    result = benchmark(train_path, params, steps=3, warmup_steps=1)

    assert result["wall_clock_s"] >= 0.0
    assert result["profiled_wall_clock_s"] >= 0.0
    assert result["profiler_total_cpu_s"] > 0.0
    assert result["overhead_ratio"] > 0.0
    assert len(result["top"]) <= 3
    shares = [row["share"] for row in result["top"]]
    assert all(0.0 <= share <= 1.0 for share in shares)
    # Разбор отсортирован, поэтому первый оператор не дешевле последнего.
    assert shares == sorted(shares, reverse=True)


@pytest.mark.unit
def test_benchmark_print_report_writes_the_comparison(capsys) -> None:
    from mlops.benchmark import print_report

    print_report(
        {
            "steps": 3,
            "device": "cpu",
            "wall_clock_s": 0.5,
            "profiled_wall_clock_s": 1.5,
            "profiler_total_cpu_s": 0.25,
            "overhead_ratio": 0.5,
            "event_count": 4,
            "top": [
                {"name": "aten::mm", "self_cpu_s": 0.2, "share": 0.8},
                {
                    "name": "a_very_long_operator_name_here",
                    "self_cpu_s": 0.05,
                    "share": 0.2,
                },
            ],
        }
    )
    output = capsys.readouterr().out
    for label in (
        "wall_clock_s",
        "profiled_wall_clock_s",
        "profiler_total_cpu_s",
        "instrumentation_x",
        "profiler_vs_wall_x",
        "aten::mm",
    ):
        assert label in output
    # Длинные имена операторов обрезаются, чтобы таблица оставалась ровной.
    assert "a_very_long_operator_nam..." in output


# Профайлер памяти: без расписания записывается каждый шаг, что и нужно для
# диагностики памяти; проверяется таблица и счётчик событий.


@pytest.mark.integration
def test_profile_memory_returns_table_and_event_count(
    tmp_path: Path,
    tiny_train_csv: tuple[Path, Params],
) -> None:
    from mlops.profiling import profile_memory

    train_path, params = tiny_train_csv
    result = profile_memory(train_path, params, steps=2)

    assert isinstance(result["memory_table"], str) and result["memory_table"].strip()
    assert result["event_count"] > 0
    assert result["steps"] == 2
    assert result["peak_memory_mb"] >= 0.0
    assert result["device"] == str(resolve_device())


# Связка с CLI: подкоманда ``profile`` должна падать явно, а не профилировать
# данные, которых пайплайн не производил.


@pytest.mark.unit
def test_run_profile_requires_the_prepared_split(pipeline_root: Path) -> None:
    from mlops.cli import run_profile
    from mlops.config import Paths

    with pytest.raises(FileNotFoundError, match="train split not found"):
        run_profile(Paths(root=pipeline_root), steps=1)


@pytest.mark.integration
def test_run_profile_writes_every_artefact(pipeline_root: Path) -> None:
    from mlops.cli import run_generate, run_prepare, run_profile
    from mlops.config import Paths

    paths = Paths(root=pipeline_root)
    run_generate(paths)
    run_prepare(paths)

    output = pipeline_root / "profiling"
    result = run_profile(
        paths,
        steps=3,
        output_dir=output,
        check_nan=True,
        wait=0,
        warmup=0,
        active=1,
        repeat=1,
    )

    for name in ("trace.json", "cpu_table.txt", "memory_table.txt"):
        assert (output / name).exists(), name
    gradient_norms_file = output / "gradient_norms.json"
    assert gradient_norms_file.exists()
    stored = json.loads(gradient_norms_file.read_text(encoding="utf-8"))
    assert "total" in stored
    assert result["non_finite_gradients"] == []
    assert Path(result["trace_path"]).exists()
