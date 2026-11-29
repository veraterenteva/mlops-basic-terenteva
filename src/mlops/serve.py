"""Сервис инференса на FastAPI, который считает только через onnxruntime.

Модуль не импортирует ничего из обучающего стека: ни torch, ни mlops.model,
ни mlops.export, ни mlflow, ни dvc. Именно поэтому сервисный образ в разы
меньше тренерского, и это проверяется тестом, который импортирует модуль в
отдельном процессе и убеждается, что torch в sys.modules не появился.

Opset сервис читает из файла сам: onnxruntime не отдаёт список opset_import, а
пакет onnx ради одного целого числа в контейнер не нужен. Неудачная загрузка
графа не валит процесс: /health отвечает 503, и это состояние «не готов»,
которое можно перерасти.

Доступ к /predict можно закрыть общим ключом из ``MLOPS_API_KEY``: если
переменная пуста или не задана, сервис ведёт себя как раньше. /health при
закрытом /predict остаётся открытым, иначе пробы готовности перестали бы
проходить.
"""

from __future__ import annotations

import hmac
import logging
import os
import sys
import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

#: Переменная окружения с путём к графу внутри контейнера.
MODEL_PATH_ENV = "MLOPS_MODEL_PATH"

#: Переменная окружения с общим ключом доступа; пустая — авторизации нет.
API_KEY_ENV = "MLOPS_API_KEY"

#: Заголовок, в котором клиент присылает ключ.
API_KEY_HEADER = "X-API-Key"

#: Куда сервисный образ ждёт монтирование модели, а не COPY.
DEFAULT_MODEL_PATH = "/models/model.onnx"

#: Только CPU: видеокарты в проекте нет, и заявлять обратное было бы неправдой.
PROVIDERS = ["CPUExecutionProvider"]

#: Домены, которые в ``opset_import`` означают стандартный набор операторов.
_DEFAULT_OPSET_DOMAINS = frozenset({"", "ai.onnx"})

LOGGER = logging.getLogger("mlops.serve")


class _StdoutHandler(logging.StreamHandler):
    """Обработчик, который берёт ``sys.stdout`` в момент записи, а не при импорте.

    ``StreamHandler(sys.stdout)`` запоминает поток навсегда, поэтому под pytest
    с ``capsys`` строки уходили бы мимо перехвата. Ленивое обращение к потоку
    делает один и тот же логгер годным и для ``docker logs``, и для тестов.
    """

    @property
    def stream(self) -> Any:  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, value: Any) -> None:  # noqa: ARG002 - required by the base class
        """Значение, которое присваивает ``StreamHandler.__init__``, не нужно."""


#: Признак того, что обработчик уже добавлен. Обычная переменная модуля, а не
#: поле логгера: у ``logging.Logger`` такого поля нет, а динамический атрибут
#: ломает проверку типов и дублируется при перезагрузке модуля.
_LOGGING_CONFIGURED = False


def _configure_logging() -> None:
    """Добавить один обработчик stdout с уровнем из ``MLOPS_LOG_LEVEL``, один раз.

    ``propagate`` выключен, чтобы строка не печаталась дважды, когда uvicorn уже
    настроил корневой логгер.
    """
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    level_name = os.environ.get("MLOPS_LOG_LEVEL", "INFO").upper()
    LOGGER.setLevel(getattr(logging, level_name, logging.INFO))
    handler = _StdoutHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.propagate = False
    _LOGGING_CONFIGURED = True


_configure_logging()


class ModelUnavailable(RuntimeError):
    """Граф не загрузился; ``/health`` отвечает 503 вместо падения."""


# Формат protobuf
# ===============
# Для opset важны два типа полей: varint (0) для номера версии и
# length-delimited (2) для вложенных сообщений и строк.


def _read_varint(payload: bytes, position: int) -> tuple[int, int]:
    """Прочитать один varint, вернуть ``(значение, следующая позиция)``."""
    value = 0
    shift = 0
    while True:
        if position >= len(payload):
            raise ValueError("truncated varint")
        byte = payload[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, position
        shift += 7
        if shift > 63:
            raise ValueError("varint longer than 64 bits")


def _iter_fields(payload: bytes) -> Iterator[tuple[int, int, Any]]:
    """Перебрать поля одного protobuf-сообщения как ``(номер, тип, значение)``.

    Неизвестный тип поля — ошибка, а не догадка: молча разобрать граф неправильно
    хуже, чем вернуть ``None``.
    """
    position = 0
    total = len(payload)
    while position < total:
        key, position = _read_varint(payload, position)
        number, wire = key >> 3, key & 0x07
        if wire == 0:
            value, position = _read_varint(payload, position)
            yield number, wire, value
        elif wire == 2:
            length, position = _read_varint(payload, position)
            end = position + length
            if end > total:
                raise ValueError("length-delimited field runs past the buffer")
            yield number, wire, payload[position:end]
            position = end
        elif wire == 1:
            if position + 8 > total:
                raise ValueError("truncated 64-bit field")
            yield number, wire, payload[position : position + 8]
            position += 8
        elif wire == 5:
            if position + 4 > total:
                raise ValueError("truncated 32-bit field")
            yield number, wire, payload[position : position + 4]
            position += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")


def read_opset(path: Path) -> int | None:
    """Вернуть opset стандартного домена из файла, если его удалось прочитать.

    ``ModelProto.opset_import`` — поле 8, внутри лежит ``OperatorSetIdProto`` с
    доменом в поле 1 и версией в поле 2. Любая ошибка чтения даёт ``None``,
    потому что метаданные не должны ронять сервис.
    """
    try:
        payload = path.read_bytes()
        for number, wire, value in _iter_fields(payload):
            if number != 8 or wire != 2:
                continue
            domain = ""
            version: int | None = None
            for sub_number, sub_wire, sub_value in _iter_fields(value):
                if sub_number == 1 and sub_wire == 2:
                    domain = bytes(sub_value).decode("utf-8", "replace")
                elif sub_number == 2 and sub_wire == 0:
                    version = int(sub_value)
            if version is not None and domain in _DEFAULT_OPSET_DOMAINS:
                return version
    except (OSError, ValueError):
        return None
    return None


# Загрузка графа
# ==============


@dataclass(frozen=True)
class LoadedGraph:
    """Открытая сессия и то, что о ней сообщает ``/health``."""

    path: Path
    session: ort.InferenceSession = field(repr=False, compare=False)
    n_features: int
    opset: int | None
    input_name: str
    output_name: str
    providers: list[str] = field(default_factory=list)


def model_path() -> Path:
    """Определить путь к графу, читая ``MLOPS_MODEL_PATH`` при каждом вызове.

    Переменная читается лениво, чтобы тест мог её поменять и увидеть другой ответ
    без перезагрузки модуля.
    """
    return Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))


def _load_graph(path: Path) -> LoadedGraph:
    """Открыть граф по ``path`` и отказаться от всего, что сервис не обслужит.

    Ширина входа берётся из графа, а не из ``params.yaml``: в контейнере нет
    файла параметров, и сервис не должен доверять отдельному документу, который
    может разойтись с загруженными весами.
    """
    if not path.exists():
        raise ModelUnavailable(
            f"ONNX graph not found at {path}. Mount it read-only, e.g. "
            f"`-v <host>/data:/models:ro -e {MODEL_PATH_ENV}=/models/model.onnx`."
        )
    try:
        session = ort.InferenceSession(str(path), providers=PROVIDERS)
    except Exception as exc:  # onnxruntime raises several unrelated types
        raise ModelUnavailable(f"onnxruntime could not load {path}: {exc}") from exc

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ModelUnavailable(
            f"expected exactly one input and one output, got {len(inputs)} and "
            f"{len(outputs)}"
        )

    shape = list(inputs[0].shape)
    width = shape[-1] if shape else None
    if not isinstance(width, int) or width <= 0:
        raise ModelUnavailable(
            f"input {inputs[0].name!r} has shape {shape}, which does not pin the "
            "feature count; a serving contract needs a static last dimension"
        )

    return LoadedGraph(
        path=path,
        session=session,
        n_features=width,
        opset=read_opset(path),
        input_name=inputs[0].name,
        output_name=outputs[0].name,
        # ``get_providers`` объявлен как ``Sequence[str]``, а в датаклассе список,
        # потому что ``/health`` отдаёт его в JSON.
        providers=list(session.get_providers()),
    )


#: Только успешные загрузки, ключ — абсолютный путь.
_CACHE: dict[Path, LoadedGraph] = {}


def reset_cache() -> None:
    """Сбросить кэш сессий; нужно тестам и режиму с перезагрузкой."""
    _CACHE.clear()


def get_graph() -> LoadedGraph:
    """Вернуть сессию для настроенного пути, загрузив её при необходимости."""
    path = model_path()
    cached = _CACHE.get(path)
    if cached is None:
        cached = _load_graph(path)
        _CACHE[path] = cached
        LOGGER.info(
            "loaded graph path=%s n_features=%d opset=%s providers=%s",
            path,
            cached.n_features,
            cached.opset,
            ",".join(cached.providers),
        )
    return cached


# Схемы запроса и ответа
# ======================


class PredictRequest(BaseModel):
    """Один батч строк, каждая строка — вектор чисел фиксированной длины.

    Pydantic проверяет форму JSON, а ширину и пустоту сверяет обработчик с
    загруженным графом: только граф знает ожидаемое число признаков, и его
    сообщение «expected 3, got 2» понятнее общего текста pydantic.
    """

    features: list[list[float]] = Field(
        ...,
        description="Rows of features; every row must have the graph's width.",
        examples=[[[1.0, 2.0, 3.0]]],
    )


class PredictResponse(BaseModel):
    """Предсказания в порядке запроса и число строк."""

    predictions: list[float]
    n_rows: int


class HealthResponse(BaseModel):
    """Ответ готового сервиса."""

    status: str
    model_path: str
    n_features: int
    opset: int | None
    providers: list[str]


def _predict(graph: LoadedGraph, rows: list[list[float]]) -> list[float]:
    """Прогнать граф по проверенным строкам и развернуть единственный выход."""
    matrix = np.asarray(rows, dtype=np.float32)
    raw = graph.session.run([graph.output_name], {graph.input_name: matrix})[0]
    return [float(value) for value in np.asarray(raw).reshape(-1)]


# Ключ доступа к /predict
# =======================


def api_key() -> str:
    """Вернуть настроенный ключ, читая ``MLOPS_API_KEY`` при каждом вызове.

    Пустая строка означает «авторизация выключена». Переменная читается лениво,
    чтобы тест мог включить и выключить ключ без перезагрузки модуля, как это
    уже сделано для пути к графу.
    """
    return os.environ.get(API_KEY_ENV, "").strip()


def require_api_key(request: Request) -> None:
    """Отклонить запрос без верного ``X-API-Key``, если ключ настроен.

    Сравнение идёт через :func:`hmac.compare_digest`: обычное ``==`` выходит из
    цикла на первом несовпавшем байте, и по времени ответа ключ можно подбирать
    посимвольно. Для лабораторного ключа это перестраховка, но она ничего не
    стоит и не оставляет в коде места, где о ней забыли.
    """
    expected = api_key()
    if not expected:
        return
    provided = request.headers.get(API_KEY_HEADER, "")
    if not hmac.compare_digest(provided, expected):
        LOGGER.warning(
            "rejected %s %s: missing or wrong %s header",
            request.method,
            request.url.path,
            API_KEY_HEADER,
        )
        raise HTTPException(
            status_code=401,
            detail=(
                f"missing or wrong {API_KEY_HEADER} header: this deployment "
                f"requires the shared key from {API_KEY_ENV}"
            ),
        )


# Приложение
# ==========


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    """Попробовать загрузить граф при старте, но не отказываться стартовать без него.

    Контейнер, который выходит без монтирования, нечем опросить: остаются только
    логи, а оркестратор видит цикл перезапусков. Живой процесс с 503 на
    ``/health`` и честнее, и отлаживается проще.
    """
    try:
        graph = get_graph()
    except ModelUnavailable as exc:
        LOGGER.warning("model unavailable at startup: %s", exc)
    else:
        LOGGER.info(
            "serving %s with %d features (opset %s)",
            graph.path,
            graph.n_features,
            graph.opset,
        )
    yield


app = FastAPI(
    title="mlops inference service",
    version="0.1.0",
    summary="Scores rows with onnxruntime; no torch inside the image.",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next: Any) -> Any:
    """Писать ровно одну строку в stdout на запрос, уже после ответа.

    Число строк берётся из ``request.state``, которую заполняет обработчик, так
    что для ``/health`` в логе стоит ``rows=0``. Время считается вокруг всего
    вызова и включает сам инференс.
    """
    start = time.perf_counter()
    request.state.rows = 0
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        LOGGER.exception(
            "%s %s rows=%d status=500 %.1fms",
            request.method,
            request.url.path,
            getattr(request.state, "rows", 0),
            elapsed_ms,
        )
        raise
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    LOGGER.info(
        "%s %s rows=%d status=%d %.1fms",
        request.method,
        request.url.path,
        getattr(request.state, "rows", 0),
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get("/health", response_model=HealthResponse)
def health() -> Any:
    """Сообщить готовность, путь, ширину входа и opset.

    Если граф отсутствует или нечитаем, ответ — 503 с JSON-телом, а не трассировка,
    чтобы проба отличала «не готов» от «сломан».
    """
    path = model_path()
    try:
        graph = get_graph()
    except ModelUnavailable as exc:
        LOGGER.warning("health check failed: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "model_path": str(path),
                "error": str(exc),
            },
        )
    return HealthResponse(
        status="ok",
        model_path=str(graph.path),
        n_features=graph.n_features,
        opset=graph.opset,
        providers=graph.providers,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(
    payload: PredictRequest,
    request: Request,
    _: None = Depends(require_api_key),
) -> PredictResponse:
    """Посчитать батч, сверяя ширину и пустоту с самим графом.

    Проверка ключа стоит зависимостью, а не первой строкой тела: так она видна
    в описании ручки и выполняется до разбора тела. Без настроенного ключа
    :func:`require_api_key` ничего не делает, и ручка остаётся открытой, как в
    ДЗ8.
    """
    rows = [[float(value) for value in row] for row in payload.features]
    request.state.rows = len(rows)

    try:
        graph = get_graph()
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not rows:
        raise HTTPException(
            status_code=422,
            detail="features must not be empty: got 0 rows, expected at least 1",
        )

    expected = graph.n_features
    for index, row in enumerate(rows):
        if len(row) != expected:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"wrong feature count in row {index}: expected {expected}, "
                    f"got {len(row)}"
                ),
            )

    predictions = _predict(graph, rows)
    if len(predictions) != len(rows):
        raise HTTPException(
            status_code=500,
            detail=(
                f"graph returned {len(predictions)} values for {len(rows)} rows; "
                "the batch axis is not batch-preserving"
            ),
        )
    return PredictResponse(predictions=predictions, n_rows=len(rows))
