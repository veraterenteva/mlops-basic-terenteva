"""Экспорт обученного регрессора в ONNX и проверка, что перевод верен.

``data/model.pt`` — это pickle, его открывает только процесс с torch, нашим
классом ``mlops.model.RegressionMLP`` и совместимой версией torch. ONNX — это
формат файла с моделью, который читают разные программы, а не только PyTorch.
Паритет в этом модуле проверяется потому, что перевод мог незаметно изменить
функцию модели, и без проверки такой файл нельзя отдавать сервису.

opset — номер версии набора операций в формате ONNX, от него зависит, какие
операции файл может содержать. Здесь используется 20: это максимум, который
поддерживает экспортёр TorchScript в текущей сборке torch.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import onnx
import onnxruntime as ort

if TYPE_CHECKING:
    # ``mlops.model`` тянет torch. Путь, который считает только через
    # onnxruntime, не должен его импортировать, поэтому типы живут здесь, а
    # настоящий импорт делается внутри двух функций, которым torch нужен.
    from mlops.model import ModelConfig, RegressionMLP

#: Максимальный opset, который поддерживает экспортёр TorchScript этой сборки.
ONNX_OPSET = 20

#: Имена в графе: сервис обращается к тензорам по ним.
INPUT_NAME = "features"
OUTPUT_NAME = "prediction"

#: Только CPU: GPU в проекте нет.
PROVIDERS: list[str] = ["CPUExecutionProvider"]


class TensorInfo(TypedDict):
    """Вход или выход графа; размер батча может быть символьным."""

    name: str
    dtype: str
    shape: list[str | int]


class VerifyReport(TypedDict):
    """То, что :func:`verify_onnx` прочитала обратно из файла на диске."""

    opset: int
    nodes: int
    initializers: int
    inputs: list[TensorInfo]
    outputs: list[TensorInfo]
    file_bytes: int


class ParityReport(TypedDict):
    """Совпадение ответов модели PyTorch и сессии ONNX на одних и тех же строках."""

    max_abs_diff: float
    mean_abs_diff: float
    rows: int
    atol: float
    passed: bool


class BenchmarkReport(TypedDict):
    """Сравнение по времени, миллисекунды на вызов, прогрев отброшен."""

    torch_ms: float
    onnx_ms: float
    speedup: float


def _tensor_info(value_info: onnx.ValueInfoProto) -> TensorInfo:
    """Описывает ``ValueInfoProto`` именем, типом элемента и формой.

    Символьный размер остаётся строкой (``batch``), фиксированный становится
    числом — именно эту разницу и проверяют тесты динамического батча.
    """
    tensor = value_info.type.tensor_type
    shape: list[str | int] = []
    for dim in tensor.shape.dim:
        if dim.HasField("dim_param"):
            shape.append(dim.dim_param)
        else:
            shape.append(int(dim.dim_value))
    return {
        "name": value_info.name,
        "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
        "shape": shape,
    }


def open_session(path: Path) -> ort.InferenceSession:
    """Открывает ``path`` только на CPU.

    Отдельная функция нужна и проверке паритета, и CLI, и ещё потому, что
    отсутствующий файл должен давать одну понятную строку, а не длинный
    трейсбек onnxruntime.
    """
    if not path.exists():
        raise FileNotFoundError(f"onnx model not found: {path}")
    return ort.InferenceSession(str(path), providers=PROVIDERS)


def export_onnx(
    model: RegressionMLP,
    config: ModelConfig,
    output: Path,
    opset: int = ONNX_OPSET,
    dynamic_batch: bool = True,
) -> Path:
    """Пишет ``model`` в ``output`` как граф ONNX и возвращает путь.

    ``dynamic_batch=True`` делает нулевую ось входа и выхода символьной
    (``batch``), а не привязанной к одной строке, на которой шла трассировка.
    Сервис получает от одной строки до тысяч, и граф с фиксированным батчем
    отверг бы запрос на 64 строки.

    ``dynamo=False`` выбирает экспортёр TorchScript; почему не используется
    экспортёр dynamo по умолчанию, сказано в докстринге модуля.
    """
    import torch

    if opset > ONNX_OPSET:
        raise ValueError(
            f"opset {opset} is not supported by the TorchScript exporter "
            f"(maximum {ONNX_OPSET})"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    # ``eval`` выключает поведение dropout и batchnorm из режима обучения.
    # Сейчас в сети их нет, но экспорт из режима обучения тихо изменил бы
    # функцию модели, как только такой слой появится.
    model.eval()

    dummy = torch.zeros(1, config.n_features, dtype=torch.float32)
    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_batch:
        dynamic_axes = {
            INPUT_NAME: {0: "batch"},
            OUTPUT_NAME: {0: "batch"},
        }

    torch.onnx.export(
        model,
        (dummy,),
        str(output),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        dynamo=False,
    )
    return output


def verify_onnx(
    path: Path,
    config: ModelConfig,
    opset: int = ONNX_OPSET,
    require_dynamic_batch: bool = True,
) -> VerifyReport:
    """Читает файл обратно и проверяет контракт графа, на который смотрит сервис.

    Прочитать файл нужно отдельно: экспортёр может молча срезать opset (так он
    и делает для 21–24), а неверная ширина входа или фиксированный батч видны
    только на настоящем запросе. Здесь всё проверяется один раз и без сети.
    """
    parsed = onnx.load(str(path))
    recorded = {
        entry.domain or "ai.onnx": int(entry.version) for entry in parsed.opset_import
    }
    if recorded.get("ai.onnx") != opset:
        raise ValueError(f"expected ai.onnx opset {opset}, file records {recorded}")

    graph = parsed.graph
    inputs = [_tensor_info(value) for value in graph.input]
    outputs = [_tensor_info(value) for value in graph.output]

    if [info["name"] for info in inputs] != [INPUT_NAME]:
        raise ValueError(f"expected one input named {INPUT_NAME!r}, got {inputs}")
    if [info["name"] for info in outputs] != [OUTPUT_NAME]:
        raise ValueError(f"expected one output named {OUTPUT_NAME!r}, got {outputs}")

    input_shape = inputs[0]["shape"]
    output_shape = outputs[0]["shape"]
    if input_shape[-1] != config.n_features:
        raise ValueError(
            f"input width is {input_shape[-1]}, config says {config.n_features}"
        )
    if output_shape[-1] != 1:
        raise ValueError(f"output width is {output_shape[-1]}, expected 1")
    if require_dynamic_batch:
        if not isinstance(input_shape[0], str) or not isinstance(output_shape[0], str):
            raise ValueError(
                "batch dimension is static "
                f"(input {input_shape}, output {output_shape}); "
                "the serving contract requires a dynamic batch axis"
            )

    return {
        "opset": int(recorded["ai.onnx"]),
        "nodes": len(graph.node),
        "initializers": len(graph.initializer),
        "inputs": inputs,
        "outputs": outputs,
        "file_bytes": path.stat().st_size,
    }


def _as_matrix(features: Sequence[Sequence[float]]) -> np.ndarray:
    """Собирает строки в матрицу ``float32``, которую ждут и torch, и onnxruntime.

    Тип здесь важен: граф трассировался тензорами ``torch.float32``, а
    onnxruntime отвергает ``float64`` на входе.
    """
    rows = [[float(value) for value in row] for row in features]
    if not rows:
        raise ValueError("features must not be empty")
    return np.asarray(rows, dtype=np.float32)


def _run_session(session: ort.InferenceSession, matrix: np.ndarray) -> list[float]:
    """Запускает граф и разворачивает единственный выход в список чисел.

    ``InferenceSession.run`` объявлен как ``list`` из разных типов, поэтому
    приведение к числам делается в одном месте, а не на каждом вызове.
    """
    raw = session.run([OUTPUT_NAME], {INPUT_NAME: matrix})[0]
    return [float(value) for value in np.asarray(raw).reshape(-1)]


def parity_check(
    model: RegressionMLP,
    onnx_path: Path,
    features: list[list[float]],
    atol: float = 1e-5,
) -> ParityReport:
    """Считает torch и onnxruntime на одних строках и сравнивает предсказания.

    Допуск задан в абсолютных единицах, потому что цель стандартизована и по
    величине близка к единице. ``1e-5`` намного строже любой ошибки, которая
    важна для потребителя метрики, и при этом покрывает перестановку слагаемых
    во float32, которую рантаймы делают по-разному.
    """
    from mlops.model import predict

    torch_predictions = predict(model, features)
    matrix = _as_matrix(features)
    session = open_session(onnx_path)
    onnx_predictions = _run_session(session, matrix)

    differences = [
        abs(left - right)
        for left, right in zip(torch_predictions, onnx_predictions, strict=True)
    ]
    max_abs_diff = max(differences)
    mean_abs_diff = sum(differences) / len(differences)
    return {
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "rows": len(differences),
        "atol": atol,
        "passed": max_abs_diff <= atol,
    }


def _elapsed_ms(call: Callable[[], Any], repeats: int) -> float:
    """Среднее время ``call`` за ``repeats`` вызовов, в миллисекундах."""
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    return (time.perf_counter() - start) * 1000.0 / repeats


def benchmark_onnx(
    model: RegressionMLP,
    onnx_path: Path,
    features: list[list[float]],
    repeats: int = 200,
) -> BenchmarkReport:
    """Сравнивает время torch и onnxruntime на одном батче.

    Оба пути один раз прогреваются, и эти вызовы отбрасываются: первый вызов
    новой сессии платит за инициализацию библиотеки, а первый вызов torch — за
    ленивую сборку autograd. Иначе сравнение было бы между холодным и тёплым.

    Две замыкающие функции сделаны симметричными: обе принимают список строк,
    обе переводят его во ``float32`` внутри замеряемого участка и обе
    возвращают числа. ``speedup`` равно ``torch_ms / onnx_ms``, и значение
    больше единицы означает, что быстрее ONNX. На этой машине ONNX выигрывает
    примерно втрое, но причина не в лучших ядрах: сеть на 353 параметра почти
    ничего не считает, и выигрыш даёт отказ от пяти вызовов Python на запрос.
    """
    from mlops.model import predict

    session = open_session(onnx_path)
    width = session.get_inputs()[0].shape[-1]
    n_features = model.config.n_features

    def torch_call() -> Any:
        """Путь torch: список строк на входе, числа на выходе."""
        return predict(model, features)

    def onnx_call() -> Any:
        """Путь onnxruntime: те же входы, те же проверки, тот же выход."""
        rows = [[float(value) for value in row] for row in features]
        if isinstance(width, int):
            for row in rows:
                if len(row) != width:
                    raise ValueError(f"expected {width} features per row")
        if n_features != width:
            raise ValueError("model and graph disagree on the feature count")
        return _run_session(session, np.asarray(rows, dtype=np.float32))

    # Прогрев, который отбрасывается намеренно.
    torch_call()
    onnx_call()

    torch_ms = _elapsed_ms(torch_call, repeats)
    onnx_ms = _elapsed_ms(onnx_call, repeats)
    return {
        "torch_ms": torch_ms,
        "onnx_ms": onnx_ms,
        "speedup": torch_ms / onnx_ms if onnx_ms > 0 else 0.0,
    }


def onnx_predict(path: Path, features: Sequence[Sequence[float]]) -> list[float]:
    """Предсказывает только через onnxruntime; torch здесь не импортируется.

    Эту функцию вызывает подкоманда ``onnx-predict``: ни импорта
    ``mlops.model``, ни чекпоинта, ни привязки к версии torch. Проверка ширины
    строки повторяет :func:`mlops.model.predict`, чтобы кривая строка падала с
    ошибкой, а не читалась молча по-другому.
    """
    if not features:
        return []
    session = open_session(path)
    expected = session.get_inputs()[0].shape[-1]
    rows = [[float(value) for value in row] for row in features]
    if isinstance(expected, int):
        for row in rows:
            if len(row) != expected:
                raise ValueError(
                    f"expected {expected} features per row, got {len(row)}"
                )
    return _run_session(session, np.asarray(rows, dtype=np.float32))
