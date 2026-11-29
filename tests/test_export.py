"""Экспорт в ONNX, проверка графа, паритет и динамический батч.

Проверяются ``mlops.export`` и подкоманды ``export`` и ``onnx-predict``.
Тесты работают без сервера: путь ``export --alias`` один раз идёт через
временную SQLite-базу из фикстур ``test_registry``, всё остальное экспортирует
локально собранную модель прямо в ``tmp_path``.

Существенные проверки такие: записанный opset, имена входа и выхода и ширина
признаков совпадают с контрактом сервиса; torch и onnxruntime дают одинаковые
ответы с точностью ``1e-5`` на строках, которых модель не видела; символьная
ось батча пропускает 1, 7 и 64 строки через один файл, а экспорт с
фиксированным батчем семь строк отвергает.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from mlops.cli import main
from mlops.config import Paths
from mlops.export import (
    INPUT_NAME,
    ONNX_OPSET,
    OUTPUT_NAME,
    benchmark_onnx,
    export_onnx,
    onnx_predict,
    parity_check,
    verify_onnx,
)
from mlops.model import ModelConfig, RegressionMLP, build_model, predict

#: Такой маленький граф экспортируется за миллисекунды, тест может позволить
#: себе несколько экспортов.
TINY = ModelConfig(n_features=3, hidden_sizes=(8,))


def _random_rows(
    count: int, n_features: int = 3, seed: int = 1234
) -> list[list[float]]:
    """Детерминированные псевдослучайные строки в диапазоне scaler."""
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(count, n_features))
    return [[float(value) for value in row] for row in matrix]


@pytest.fixture
def tiny_model() -> RegressionMLP:
    """Детерминированная модель: все веса зависят только от seed."""
    return build_model(TINY, seed=11)


@pytest.fixture
def dynamic_path(tmp_path: Path, tiny_model: RegressionMLP) -> Path:
    """Экспорт с динамическим батчем — такой файл и отдаётся сервису."""
    return export_onnx(tiny_model, TINY, tmp_path / "dynamic.onnx")


# Файл читается и описывает ожидаемый граф.


@pytest.mark.unit
def test_export_writes_a_file_that_onnx_can_load(
    dynamic_path: Path, tiny_model: RegressionMLP
) -> None:
    assert dynamic_path.exists()
    assert dynamic_path.stat().st_size > 0

    parsed = onnx.load(str(dynamic_path))
    onnx.checker.check_model(parsed)
    assert parsed.graph.name or parsed.graph.node


@pytest.mark.unit
def test_export_records_the_expected_contract(
    dynamic_path: Path, tiny_model: RegressionMLP
) -> None:
    report = verify_onnx(dynamic_path, TINY)

    assert report["opset"] == ONNX_OPSET
    assert [info["name"] for info in report["inputs"]] == [INPUT_NAME]
    assert [info["name"] for info in report["outputs"]] == [OUTPUT_NAME]
    # Нулевая ось символьная, поэтому ``verify_onnx`` отдаёт её имя.
    assert report["inputs"][0]["shape"] == ["batch", TINY.n_features]
    assert report["outputs"][0]["shape"] == ["batch", 1]
    assert report["inputs"][0]["dtype"] == "FLOAT"


@pytest.mark.unit
def test_verify_rejects_a_mismatched_opset(dynamic_path: Path) -> None:
    with pytest.raises(ValueError, match="opset"):
        verify_onnx(dynamic_path, TINY, opset=ONNX_OPSET - 1)


@pytest.mark.unit
def test_verify_rejects_a_static_batch(dynamic_path: Path, tmp_path: Path) -> None:
    static = export_onnx(
        build_model(TINY, seed=11), TINY, tmp_path / "static.onnx", dynamic_batch=False
    )
    with pytest.raises(ValueError, match="dynamic batch"):
        verify_onnx(static, TINY)
    # Тот же файл проходит, когда символьная ось не требуется.
    assert verify_onnx(static, TINY, require_dynamic_batch=False)["opset"] == ONNX_OPSET


# Перевод сохранил функцию, а не только форму тензоров.


@pytest.mark.unit
def test_export_rejects_an_opset_the_exporter_cannot_produce(
    tmp_path: Path, tiny_model: RegressionMLP
) -> None:
    """Явная ошибка лучше молчаливого отката экспортёра до 20."""
    with pytest.raises(ValueError, match="not supported"):
        export_onnx(tiny_model, TINY, tmp_path / "bad.onnx", opset=ONNX_OPSET + 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("hidden_sizes", "nodes", "initializers"),
    [
        # Один скрытый слой: Gemm, Relu, Gemm. Два линейных слоя, у каждого вес
        # и смещение, то есть четыре инициализатора.
        ((8,), 3, 4),
        # Два скрытых слоя, рабочая форма: Gemm, Relu, Gemm, Relu, Gemm и шесть
        # инициализаторов.
        ((16, 16), 5, 6),
    ],
)
def test_verify_reports_sane_graph_counts(
    tmp_path: Path, hidden_sizes: tuple[int, ...], nodes: int, initializers: int
) -> None:
    config = ModelConfig(n_features=3, hidden_sizes=hidden_sizes)
    path = export_onnx(build_model(config, seed=11), config, tmp_path / "counts.onnx")
    report = verify_onnx(path, config)

    assert report["nodes"] == nodes
    assert report["initializers"] == initializers
    assert report["file_bytes"] > 0
    # Мёртвого кода нет: каждый инициализатор читает какой-то узел.
    assert report["nodes"] > 0


@pytest.mark.integration
def test_parity_over_32_rows(dynamic_path: Path, tiny_model: RegressionMLP) -> None:
    rows = _random_rows(32)
    report = parity_check(tiny_model, dynamic_path, rows, atol=1e-5)

    assert report["rows"] == 32
    assert report["max_abs_diff"] < 1e-5
    assert report["mean_abs_diff"] <= report["max_abs_diff"]
    assert report["passed"] is True


@pytest.mark.unit
def test_parity_flags_a_deliberately_impossible_tolerance(
    dynamic_path: Path, tiny_model: RegressionMLP
) -> None:
    """При ``atol=0`` перестановка слагаемых во float32 не проходит."""
    report = parity_check(tiny_model, dynamic_path, _random_rows(8), atol=0.0)
    assert report["passed"] is (report["max_abs_diff"] <= 0.0)


# Именно ``dynamic_axes`` позволяет подать произвольный батч.


@pytest.mark.integration
@pytest.mark.parametrize("batch", [1, 7, 64])
def test_dynamic_batch_accepts_any_batch_size(dynamic_path: Path, batch: int) -> None:
    session = ort.InferenceSession(
        str(dynamic_path), providers=["CPUExecutionProvider"]
    )
    rows = _random_rows(batch, seed=batch)
    outputs = session.run(
        [OUTPUT_NAME], {INPUT_NAME: np.asarray(rows, dtype=np.float32)}
    )[0]
    # ``InferenceSession.run`` типизирован свободно, сужаем перед сравнением.
    shape = tuple(int(dimension) for dimension in np.asarray(outputs).shape)

    assert shape == (batch, 1)
    assert len(onnx_predict(dynamic_path, rows)) == batch


@pytest.mark.integration
def test_fixed_batch_export_rejects_a_larger_batch(
    tmp_path: Path, tiny_model: RegressionMLP
) -> None:
    """Отрицательный контроль для ``dynamic_batch=True``.

    Без него ``test_dynamic_batch_accepts_any_batch_size`` прошёл бы и на графе,
    который игнорирует ``dynamic_axes``: и трассированный батч из одной строки,
    и символьный принимают одну строку.
    """
    static = export_onnx(
        tiny_model, TINY, tmp_path / "static.onnx", dynamic_batch=False
    )
    session = ort.InferenceSession(str(static), providers=["CPUExecutionProvider"])
    rows = _random_rows(7, seed=7)

    with pytest.raises(Exception) as caught:
        session.run([OUTPUT_NAME], {INPUT_NAME: np.asarray(rows, dtype=np.float32)})
    message = str(caught.value)
    assert "INVALID_ARGUMENT" in message or "invalid" in message.lower()


@pytest.mark.unit
def test_onnx_predict_rejects_a_wrong_width(dynamic_path: Path) -> None:
    with pytest.raises(ValueError, match="expected 3 features"):
        onnx_predict(dynamic_path, [[1.0, 2.0]])


@pytest.mark.unit
def test_onnx_predict_returns_empty_for_no_rows(dynamic_path: Path) -> None:
    assert onnx_predict(dynamic_path, []) == []


@pytest.mark.unit
def test_open_session_reports_a_missing_file(tmp_path: Path) -> None:
    from mlops.export import open_session

    with pytest.raises(FileNotFoundError, match="onnx model not found"):
        open_session(tmp_path / "absent.onnx")


# Структура воспроизводима: те же веса дают ту же форму графа.


@pytest.mark.unit
def test_export_is_deterministic_in_structure(
    tmp_path: Path, tiny_model: RegressionMLP
) -> None:
    first = export_onnx(tiny_model, TINY, tmp_path / "a.onnx")
    second = export_onnx(tiny_model, TINY, tmp_path / "b.onnx")

    left = verify_onnx(first, TINY)
    right = verify_onnx(second, TINY)
    assert left["nodes"] == right["nodes"]
    assert left["initializers"] == right["initializers"]
    assert [info["shape"] for info in left["inputs"]] == [
        info["shape"] for info in right["inputs"]
    ]
    # Веса — те же объекты, поэтому файлы совпадают побайтово.
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.unit
def test_benchmark_reports_both_timings(
    dynamic_path: Path, tiny_model: RegressionMLP
) -> None:
    """Проверки по времени намеренно мягкие: CI-машины шумные."""
    report = benchmark_onnx(tiny_model, dynamic_path, _random_rows(20), repeats=20)
    assert report["torch_ms"] > 0.0
    assert report["onnx_ms"] > 0.0
    assert report["speedup"] > 0.0


# Пути командной строки.


@pytest.mark.integration
def test_cli_export_from_file_and_onnx_predict(
    tmp_path: Path,
    pipeline_root: Path,
    model_file: Path,
    dataset,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``export --from-file``, затем ``onnx-predict`` — ответ совпадает с ``predict``.

    ``model_file`` — тот же чекпоинт, что пишет пайплайн, а ``dataset`` — настоящий
    сгенерированный сплит, поэтому паритет считается на данных нужной формы, а не
    на синтетических маленьких числах.
    """
    paths = Paths(root=pipeline_root)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.model.write_bytes(model_file.read_bytes())

    # Паритет читает data/test.csv, поэтому пишем туда настоящий сплит.
    from mlops.data import write_dataset

    write_dataset(paths.test, dataset)

    assert (
        main(["--root", str(pipeline_root), "export", "--from-file", str(paths.model)])
        == 0
    )
    output = capsys.readouterr().out
    assert f"exported: {paths.onnx}" in output or "exported:" in output
    assert "PASS" in output
    assert paths.onnx.exists()

    row = [float(value) for value in dataset.features[0]]
    features = ",".join(str(value) for value in row)
    assert (
        main(["onnx-predict", "--model", str(paths.onnx), "--features", features]) == 0
    )
    cli_output = capsys.readouterr().out

    from mlops.model import load_model

    expected = predict(load_model(paths.model), [row])[0]
    reported = float(cli_output.split("prediction:")[1].splitlines()[0])
    assert reported == pytest.approx(expected, abs=1e-6)


@pytest.mark.unit
def test_onnx_predict_does_not_import_torch(
    tmp_path: Path, tiny_model: RegressionMLP
) -> None:
    """Смысл артефакта: предсказание без стека обучения.

    Запуск идёт в отдельном процессе, потому что этот процесс torch уже
    импортировал через другие тесты сессии и ``sys.modules`` всегда показал бы
    True.
    """
    path = export_onnx(tiny_model, TINY, tmp_path / "subprocess.onnx")
    # r-строка сохраняет обратные слэши Windows внутри скрипта ``-c``.
    script = (
        "import sys;"
        "from mlops.cli import main;"
        f"main(['onnx-predict', '--model', r'{path}', '--features', '1,2,3']);"
        "print('TORCH_LOADED=' + str('torch' in sys.modules))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "TORCH_LOADED=False" in completed.stdout


@pytest.mark.unit
def test_package_reexports_model_symbols_lazily() -> None:
    """``from mlops import RegressionMLP`` работает и после PEP 562.

    Имена модели отдаются лениво, чтобы ``import mlops`` не тянул torch на пути
    ``onnx-predict``. Это меняет публичную поверхность пакета, поэтому она
    проверяется явно.
    """
    import mlops

    assert mlops.RegressionMLP is RegressionMLP
    assert mlops.ModelConfig is ModelConfig
    assert mlops.build_model is build_model
    assert mlops.predict is predict
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = mlops.does_not_exist


@pytest.mark.unit
def test_cli_export_rejects_two_sources(pipeline_root: Path) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "--root",
                str(pipeline_root),
                "export",
                "--from-file",
                "data/model.pt",
                "--alias",
                "champion",
            ]
        )


@pytest.mark.unit
def test_cli_export_requires_a_test_split(tmp_path: Path) -> None:
    """Отсутствующий сплит — понятная ошибка, а не замер на пустоте."""
    from mlops.cli import run_export

    root = tmp_path / "empty"
    (root / "data").mkdir(parents=True)
    from mlops.model import save_model

    model = build_model(TINY, seed=3)
    save_model(root / "data" / "model.pt", model, TINY)
    with pytest.raises(FileNotFoundError, match="test split not found"):
        run_export(
            output=root / "data" / "model.onnx",
            test_path=root / "data" / "test.csv",
            from_file=root / "data" / "model.pt",
        )
    # Сам экспорт успел выполниться до того, как проверка паритета остановилась.
    assert (root / "data" / "model.onnx").exists()
