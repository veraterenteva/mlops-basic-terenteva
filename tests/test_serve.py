"""Тесты сервиса инференса: контракт, отказы и отсутствие torch.

Проверяется то, что важно для контейнера: ширина входа берётся из графа, а не из
константы (поэтому в фикстуре пять признаков), ответ совпадает с torch-стороной,
плохой запрос даёт 422 с обоими числами, а отсутствующий или испорченный граф —
503, а не падение при старте. Отдельный тест импортирует модуль в подпроцессе и
убеждается, что torch в ``sys.modules`` не появился: это и есть основание для
маленького сервисного образа. Без onnxruntime весь модуль пропускается, потому
что остальному набору тестов он не нужен.
"""

from __future__ import annotations

import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ort = pytest.importorskip(
    "onnxruntime",
    reason="onnxruntime is not installed; the service cannot be exercised",
)

from fastapi.testclient import TestClient  # noqa: E402

import mlops.serve as serve  # noqa: E402
from mlops.export import ONNX_OPSET, export_onnx, parity_check  # noqa: E402
from mlops.model import ModelConfig, build_model, predict  # noqa: E402

#: Не те три признака, что в ``params.yaml``: ``/health`` должен сообщать ширину,
#: прочитанную из графа, а не константу.
N_FEATURES = 5

TINY = ModelConfig(n_features=N_FEATURES, hidden_sizes=(8,))

ROWS = [[1.0, 2.0, 3.0, 4.0, 5.0], [0.5, -1.5, 2.0, 0.0, 1.0]]


@pytest.fixture
def onnx_model(tmp_path: Path) -> Path:
    """Настоящий ONNX-экспорт маленькой torch-модели в ``tmp_path``."""
    model = build_model(TINY, seed=3)
    return export_onnx(model, TINY, tmp_path / "model.onnx")


@pytest.fixture
def torch_model() -> Any:
    """Та же модель, с которой снят экспорт, для сравнения паритета."""
    return build_model(TINY, seed=3)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, onnx_model: Path) -> Iterator[TestClient]:
    """Клиент, подключённый к ``onnx_model``, с пустым кэшем модуля."""
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(onnx_model))
    serve.reset_cache()
    with TestClient(serve.app) as test_client:
        yield test_client
    serve.reset_cache()


# /health
# =======


@pytest.mark.integration
def test_health_reports_the_graph_contract(
    client: TestClient, onnx_model: Path
) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_path"] == str(onnx_model)
    # Ширина прочитана из графа, поэтому в фикстуре пять признаков.
    assert payload["n_features"] == N_FEATURES
    assert payload["opset"] == ONNX_OPSET
    assert payload["providers"] == ["CPUExecutionProvider"]


@pytest.mark.unit
def test_read_opset_parses_the_wire_format(onnx_model: Path) -> None:
    """Opset берётся из байтов protobuf, без зависимости от ``onnx``."""
    assert serve.read_opset(onnx_model) == ONNX_OPSET


# /predict
# ========


@pytest.mark.integration
def test_predict_matches_the_torch_side_of_the_parity_check(
    client: TestClient, onnx_model: Path, torch_model: Any
) -> None:
    report = parity_check(torch_model, onnx_model, ROWS)
    assert report["passed"], report

    response = client.post("/predict", json={"features": ROWS})

    assert response.status_code == 200
    payload = response.json()
    assert payload["n_rows"] == len(ROWS)
    expected = predict(torch_model, ROWS)
    for served, reference in zip(payload["predictions"], expected, strict=True):
        assert abs(served - reference) <= report["atol"]


@pytest.mark.integration
def test_predict_accepts_a_single_row_as_a_batch_of_one(client: TestClient) -> None:
    response = client.post("/predict", json={"features": [ROWS[0]]})

    assert response.status_code == 200
    assert response.json()["n_rows"] == 1


@pytest.mark.unit
def test_predict_names_the_expected_and_actual_width(client: TestClient) -> None:
    response = client.post("/predict", json={"features": [[1.0, 2.0]]})

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert f"expected {N_FEATURES}" in detail
    assert "got 2" in detail
    assert "row 0" in detail


@pytest.mark.unit
def test_predict_rejects_an_empty_batch(client: TestClient) -> None:
    response = client.post("/predict", json={"features": []})

    assert response.status_code == 422
    assert "must not be empty" in response.json()["detail"]


@pytest.mark.unit
def test_predict_rejects_a_row_that_is_not_a_list_of_numbers(
    client: TestClient,
) -> None:
    response = client.post("/predict", json={"features": [["a", "b"]]})

    assert response.status_code == 422


# Ключ доступа
# ============


@pytest.fixture
def keyed(monkeypatch: pytest.MonkeyPatch) -> str:
    """Включить авторизацию и вернуть тот ключ, который ждёт сервис."""
    value = "demo-key-123"
    monkeypatch.setenv(serve.API_KEY_ENV, value)
    return value


@pytest.mark.integration
def test_predict_stays_open_when_no_key_is_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Пустая переменная означает прежнее поведение, а не отказ всем."""
    monkeypatch.delenv(serve.API_KEY_ENV, raising=False)

    response = client.post("/predict", json={"features": [ROWS[0]]})

    assert response.status_code == 200
    assert response.json()["n_rows"] == 1


@pytest.mark.unit
def test_predict_without_the_header_is_a_401(client: TestClient, keyed: str) -> None:
    response = client.post("/predict", json={"features": [ROWS[0]]})

    assert response.status_code == 401
    assert serve.API_KEY_HEADER in response.json()["detail"]


@pytest.mark.unit
def test_predict_with_a_wrong_header_is_a_401(client: TestClient, keyed: str) -> None:
    response = client.post(
        "/predict",
        json={"features": [ROWS[0]]},
        headers={serve.API_KEY_HEADER: "not-the-key"},
    )

    assert response.status_code == 401


@pytest.mark.integration
def test_predict_with_the_right_header_is_a_200(client: TestClient, keyed: str) -> None:
    response = client.post(
        "/predict",
        json={"features": ROWS},
        headers={serve.API_KEY_HEADER: keyed},
    )

    assert response.status_code == 200
    assert response.json()["n_rows"] == len(ROWS)


@pytest.mark.integration
def test_health_stays_open_when_the_key_is_configured(
    client: TestClient, keyed: str
) -> None:
    """Пробы готовности ходят без заголовка, поэтому /health закрывать нельзя."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# Failure modes
# =============


@pytest.mark.integration
def test_health_is_503_when_the_graph_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "not-mounted.onnx"
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(missing))
    serve.reset_cache()

    with TestClient(serve.app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "unavailable"
    assert payload["model_path"] == str(missing)
    assert "not found" in payload["error"]
    serve.reset_cache()


@pytest.mark.integration
def test_predict_is_503_when_the_graph_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(tmp_path / "absent.onnx"))
    serve.reset_cache()

    with TestClient(serve.app) as client:
        response = client.post("/predict", json={"features": [ROWS[0]]})

    assert response.status_code == 503
    assert "absent.onnx" in response.json()["detail"]
    serve.reset_cache()


@pytest.mark.integration
def test_a_corrupt_graph_is_a_503_not_a_crash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """onnxruntime на плохом файле бросает разные типы; все превращаются в 503."""
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"this is definitely not an onnx graph")
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(corrupt))
    serve.reset_cache()

    with TestClient(serve.app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert "could not load" in response.json()["error"]
    serve.reset_cache()


@pytest.mark.integration
def test_a_missing_graph_is_not_cached_once_it_appears(
    monkeypatch: pytest.MonkeyPatch, onnx_model: Path, tmp_path: Path
) -> None:
    """Монтирование, появившееся после старта, подхватывается без перезапуска.

    Поэтому :func:`mlops.serve.get_graph` кэширует только успехи: закэшированный
    отказ превратил бы гонку порядка монтирования в постоянно нездоровый
    контейнер.
    """
    late = tmp_path / "late.onnx"
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(late))
    serve.reset_cache()

    with TestClient(serve.app) as client:
        assert client.get("/health").status_code == 503

        late.write_bytes(onnx_model.read_bytes())

        recovered = client.get("/health")

    assert recovered.status_code == 200
    assert recovered.json()["n_features"] == N_FEATURES
    serve.reset_cache()


# Разбор protobuf намеренно осторожный: метаданные не должны ронять сервис.
# =======================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (b"", "an empty file has no fields"),
        (b"\x80", "a varint that ends mid-continuation"),
        (b"\x0f", "wire type 7 is not valid protobuf"),
        (b"\x42\xff\x01", "a length-delimited field longer than the file"),
    ],
)
def test_read_opset_returns_none_instead_of_raising(
    tmp_path: Path, payload: bytes, reason: str
) -> None:
    path = tmp_path / "weird.onnx"
    path.write_bytes(payload)

    assert serve.read_opset(path) is None, reason


@pytest.mark.unit
def test_read_opset_returns_none_for_a_file_that_does_not_exist(tmp_path: Path) -> None:
    assert serve.read_opset(tmp_path / "gone.onnx") is None


class _StubSession:
    """Минимальная замена ``InferenceSession`` с заданной сигнатурой."""

    def __init__(self, inputs: list[Any], outputs: list[Any], rows: int = 1) -> None:
        self._inputs = inputs
        self._outputs = outputs
        self._rows = rows

    def get_inputs(self) -> list[Any]:
        return self._inputs

    def get_outputs(self) -> list[Any]:
        return self._outputs

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def run(self, names: list[str], feed: dict[str, Any]) -> list[np.ndarray]:
        return [np.zeros((self._rows, 1), dtype=np.float32)]


def _stub_input(name: str, shape: list[Any]) -> Any:
    return types.SimpleNamespace(name=name, shape=shape, type="tensor(float)")


@pytest.mark.unit
def test_a_graph_with_two_inputs_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    graph = tmp_path / "two-inputs.onnx"
    graph.write_bytes(b"placeholder")
    stub = _StubSession(
        inputs=[_stub_input("a", ["batch", 3]), _stub_input("b", ["batch", 3])],
        outputs=[_stub_input("out", ["batch", 1])],
    )
    monkeypatch.setattr(serve.ort, "InferenceSession", lambda *a, **k: stub)
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(graph))
    serve.reset_cache()

    with pytest.raises(serve.ModelUnavailable, match="exactly one input"):
        serve.get_graph()
    serve.reset_cache()


@pytest.mark.unit
def test_a_graph_without_a_static_width_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    graph = tmp_path / "dynamic-width.onnx"
    graph.write_bytes(b"placeholder")
    stub = _StubSession(
        inputs=[_stub_input("features", ["batch", "width"])],
        outputs=[_stub_input("prediction", ["batch", 1])],
    )
    monkeypatch.setattr(serve.ort, "InferenceSession", lambda *a, **k: stub)
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(graph))
    serve.reset_cache()

    with pytest.raises(serve.ModelUnavailable, match="static last dimension"):
        serve.get_graph()
    serve.reset_cache()


@pytest.mark.integration
def test_a_graph_that_loses_rows_is_a_500(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Граф, потерявший строки, — ошибка сервера, а не клиента."""
    graph = tmp_path / "shrink.onnx"
    graph.write_bytes(b"placeholder")
    stub = _StubSession(
        inputs=[_stub_input("features", ["batch", N_FEATURES])],
        outputs=[_stub_input("prediction", ["batch", 1])],
        rows=2,
    )
    monkeypatch.setattr(serve.ort, "InferenceSession", lambda *a, **k: stub)
    monkeypatch.setenv(serve.MODEL_PATH_ENV, str(graph))
    serve.reset_cache()

    with TestClient(serve.app) as client:
        response = client.post("/predict", json={"features": [ROWS[0]]})

    assert response.status_code == 500
    assert "batch axis is not batch-preserving" in response.json()["detail"]
    serve.reset_cache()


# Observability
# =============


@pytest.mark.integration
def test_every_request_emits_exactly_one_log_line(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()  # отбросить то, что напечатал lifespan

    client.get("/health")
    client.post("/predict", json={"features": ROWS})

    lines = [line for line in capsys.readouterr().out.splitlines() if "status=" in line]

    assert len(lines) == 2, lines
    assert "GET /health" in lines[0]
    assert "rows=0" in lines[0]
    assert "POST /predict" in lines[1]
    assert f"rows={len(ROWS)}" in lines[1]
    assert "200" in lines[1]
    assert "ms" in lines[1]


@pytest.mark.unit
def test_request_logging_includes_the_rows_for_a_rejected_batch(
    client: TestClient, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()

    client.post("/predict", json={"features": [[1.0, 2.0]]})

    out = capsys.readouterr().out
    assert "status=422" in out
    assert "rows=1" in out


@pytest.mark.unit
def test_configure_logging_is_idempotent() -> None:
    """Перезагрузка модуля не должна добавлять второй обработчик."""
    before = len(serve.LOGGER.handlers)
    serve._configure_logging()
    assert len(serve.LOGGER.handlers) == before


# Контракт, которым оправдан маленький образ
# =========================================


@pytest.mark.integration
def test_the_module_imports_without_torch() -> None:
    """``mlops.serve`` должен импортироваться, имея только onnxruntime и fastapi.

    Нужен подпроцесс: сам этот тест импортирует torch через ``mlops.model``, чтобы
    построить эталонную модель, поэтому внутри процесса torch всегда был бы в
    ``sys.modules``. Подпроцесс стартует с чистого интерпретатора — ровно как
    сервисный контейнер.
    """
    code = (
        "import sys;"
        "import mlops.serve;"
        "print('torch=' + str('torch' in sys.modules));"
        "print('model=' + str('mlops.model' in sys.modules));"
        "print('mlflow=' + str('mlflow' in sys.modules));"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "torch=False" in result.stdout, result.stdout
    assert "model=False" in result.stdout, result.stdout
    assert "mlflow=False" in result.stdout, result.stdout
