"""Обёртка над реестром моделей MLflow: версии, алиасы, champion и challenger.

Трекинг отвечает на вопрос «что было в этом запуске», а реестр — на вопрос
«какая модель сейчас работает». Сервис просит модель по имени и алиасу
(``models:/<name>@champion``) и не знает ни номера запуска, ни пути к файлу.

В mlflow 3 у версии модели больше нет стадий, их заменили алиасы: алиас — это
имя-указатель на конкретную версию, и его можно переставить на другую версию
одной командой. Поэтому в :func:`promote` смещённая версия помечается тегом
``archived=true`` вручную: сервер этого больше не делает.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlflow
from mlflow.entities.model_registry import ModelVersion

from mlops.model import RegressionMLP
from mlops.model import predict as predict_rows

#: Имя зарегистрированной модели в проекте. Одного имени хватает: различия
#: хранят версии, роли — алиасы.
REGISTERED_MODEL_NAME = "synthetic-regression-mlp"

#: Ролевые алиасы. ``champion`` читает сервис, ``challenger`` — кандидат,
#: которого перед публикацией сравнивают с текущей рабочей моделью.
CHAMPION = "champion"
CHALLENGER = "challenger"

#: Путь артефакта модели внутри запуска, его пишет ``mlflow.pytorch``.
MODEL_ARTIFACT_PATH = "model"

#: mlflow 3 не распаковывает pickled-модель без этой переменной: так он
#: защищается от чужих артефактов, которые выполняют код при загрузке.
ALLOW_PICKLE_LOADING_ENV = "MLFLOW_ALLOW_MODEL_CODE_EXECUTION"


@dataclass(frozen=True)
class Promotion:
    """Результат переноса алиаса: достаточно данных, чтобы напечатать разницу.

    ``previous_version`` равно ``None`` при первом назначении, когда алиаса
    ещё не было. ``version`` — версия, которой алиас принадлежит теперь, и это
    не обязательно последняя версия: перенос на старую версию и есть откат.
    """

    name: str
    alias: str
    version: str
    previous_version: str | None

    def describe(self) -> str:
        """Короткая строка для человека, её печатают CLI и ``promote``."""
        source = self.previous_version or "<unset>"
        return f"{self.alias}: {source} -> {self.version}"


def normalise_version(version: ModelVersion) -> ModelVersion:
    """Приводит ``version.version`` к строке независимо от хранилища.

    Сервер отдаёт номер версии строкой (``"1"``), локальная SQLite-база —
    числом (``1``). После приведения все вызывающие сравнивают строки и не
    попадают в ловушку ``"1" == 1``.
    """
    current = version.version
    if not isinstance(current, str):
        # У ``version`` нет публичного сеттера, поэтому пишем в приватный слот:
        # собрать сущность заново со всеми полями было бы хрупче.
        version._version = str(current)  # noqa: SLF001 - MLflow has no setter
    return version


def allow_model_code_execution() -> None:
    """Разрешает ``mlflow.pytorch`` распаковать модель в этом процессе.

    Вызывается из функции загрузки, а не при импорте: процесс, который модель
    не загружает, не должен получать флаг, снимающий защиту.
    """
    os.environ.setdefault(ALLOW_PICKLE_LOADING_ENV, "true")


def client_for(tracking_uri: str) -> mlflow.MlflowClient:
    """Создаёт клиент реестра для ``tracking_uri``.

    Адрес передаётся аргументом, а не читается из глобальной настройки: тест
    может указать на временную SQLite-базу и не ходить на сервер.
    """
    return mlflow.MlflowClient(tracking_uri=tracking_uri)


# Зарегистрированные модели
# Зарегистрированная модель — это контейнер, версии лежат внутри. Создание
# идемпотентно, поэтому ``register`` можно запускать повторно.


def ensure_registered_model(client: mlflow.MlflowClient, name: str) -> None:
    """Создаёт зарегистрированную модель ``name``, если её ещё нет."""
    try:
        client.get_registered_model(name)
    except Exception:
        client.create_registered_model(name)


def find_run_by_name(
    client: mlflow.MlflowClient, experiment: str, run_name: str
) -> str:
    """Возвращает id самого свежего неудалённого запуска с именем ``run_name``.

    Запуски ищутся по тегу ``mlflow.runName``: его показывает интерфейс, и его
    же пишет ``--run-name``. При совпадении имён побеждает более поздний
    запуск по времени старта.
    """
    experiment_obj = client.get_experiment_by_name(experiment)
    if experiment_obj is None:
        raise LookupError(f"MLflow experiment not found: {experiment}")

    runs = client.search_runs(
        experiment_ids=[experiment_obj.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise LookupError(f"no run named {run_name!r} in experiment {experiment!r}")
    return str(runs[0].info.run_id)


def run_facts(client: mlflow.MlflowClient, run_id: str) -> dict[str, Any]:
    """Собирает метрики, параметры и теги, из которых строится описание.

    Возвращает обычный словарь, чтобы :func:`build_description` оставалась
    чистой функцией и тест мог вызвать её на выдуманных значениях.
    """
    data = client.get_run(run_id).data
    metrics: dict[str, float] = dict(data.metrics)
    params: dict[str, str] = dict(data.params)
    tags: dict[str, str] = dict(data.tags)
    return {"metrics": metrics, "params": params, "tags": tags}


def build_description(
    version_source: str,
    params: dict[str, str],
    metrics: dict[str, float],
    tags: dict[str, str],
) -> str:
    """Пишет абзац, по которому через полгода понятно, что это за модель.

    В описании есть архитектура, настройки оптимизатора, полученная метрика,
    коммит и хеш данных, из которых модель обучена. Без этого номер версии
    ничего не говорит: одну модель не отличить от пятидесяти других.
    """
    hidden = params.get("hidden_sizes", "unknown")
    epochs = params.get("epochs", "unknown")
    learning_rate = params.get("learning_rate", "unknown")
    r2 = metrics.get("test_r2")
    commit = tags.get("git.commit", "unknown")
    commit_short = commit[:12] if commit != "unknown" else commit
    branch = tags.get("git.branch", "unknown")
    data_md5 = tags.get("data.raw.md5") or tags.get("dataset.raw.md5") or "unknown"
    n_rows = tags.get("dataset.raw.n_rows", "unknown")

    score = f"{r2:.6f}" if isinstance(r2, float) else "unknown"
    mse = metrics.get("test_mse")
    # mse упоминается, только если запуск его записал: у ручного запуска в
    # тесте есть одна метрика, и в описание не должно попасть "mse=unknown".
    score_text = f"test r2={score}"
    if isinstance(mse, float):
        score_text += f", test mse={mse:.6f}"
    return "\n".join(
        [
            f"synthetic-regression-mlp: RegressionMLP hidden_sizes=[{hidden}], "
            f"epochs={epochs}, learning_rate={learning_rate}.",
            f"{score_text} on a standardised 3-feature synthetic split "
            f"(data/raw.csv md5 {data_md5}, {n_rows} rows).",
            f"git commit {commit_short} (branch {branch}); source {version_source}.",
            "Feature scaling lives in data/scaler.json, not in the artefact.",
        ]
    )


# Версии
# ``create_model_version`` ссылается на готовый артефакт, а не загружает новый.
# Поэтому регистрация — отдельный шаг после обучения, и его видно в истории.


def register_from_run(
    run_id: str,
    artifact_path: str,
    name: str,
    description: str,
    tags: dict[str, str] | None = None,
    tracking_uri: str | None = None,
) -> ModelVersion:
    """Регистрирует ``runs:/<run_id>/<artifact_path>`` как новую версию ``name``.

    ``tags`` вешаются на версию, а не на запуск: они описывают именно эту
    регистрацию и остаются, даже если запуск потом удалят.
    """
    client = client_for(tracking_uri) if tracking_uri else mlflow.MlflowClient()
    ensure_registered_model(client, name)
    version = mlflow.register_model(f"runs:/{run_id}/{artifact_path}", name)
    client.update_model_version(
        name=name,
        version=version.version,
        description=description,
    )
    if tags:
        for key, value in tags.items():
            client.set_model_version_tag(name, version.version, key, value)
    return normalise_version(client.get_model_version(name, str(version.version)))


def list_versions(name: str, tracking_uri: str | None = None) -> list[ModelVersion]:
    """Возвращает все версии ``name``, отсортированные по номеру.

    MLflow отдаёт версии в порядке создания, а после восстановления из бэкапа
    порядок может отличаться, поэтому сортировка делает таблицу в CLI
    стабильной.
    """
    client = client_for(tracking_uri) if tracking_uri else mlflow.MlflowClient()
    found: Sequence[ModelVersion] = client.search_model_versions(f"name='{name}'")
    ordered = sorted(found, key=lambda version: int(version.version))
    return [normalise_version(version) for version in ordered]


# Алиасы
# Весь API ниже работает через алиасы. ``transition_model_version_stage`` —
# устаревший эквивалент из mlflow 2, его здесь намеренно нет.


def set_alias(
    client: mlflow.MlflowClient, name: str, alias: str, version: str | int
) -> None:
    """Направляет ``alias`` на ``version``; прежнюю версию не трогает."""
    client.set_registered_model_alias(name, alias, str(version))


def delete_alias(client: mlflow.MlflowClient, name: str, alias: str) -> None:
    """Удаляет ``alias`` у модели.

    Отсутствующий алиас MLflow молча принимает, поэтому вызывающий код, которому
    важно знать, было ли что-то удалено, сначала читает алиас:
    :func:`get_version_by_alias` в такой ситуации падает.
    """
    client.delete_registered_model_alias(name, alias)


def get_version_by_alias(
    name: str, alias: str, tracking_uri: str | None = None
) -> ModelVersion:
    """Разрешает ``@alias`` в версию, на которую он сейчас указывает.

    Если алиас не назначали, MLflow бросает ``MlflowException`` с текстом
    "... alias ... not found". Сервис обязан это ловить: алиас — отдельный
    объект, которого может просто не быть, и опечатка иначе станет ошибкой
    времени выполнения.
    """
    client = client_for(tracking_uri) if tracking_uri else mlflow.MlflowClient()
    return normalise_version(client.get_model_version_by_alias(name, alias))


def current_alias_version(
    client: mlflow.MlflowClient, name: str, alias: str
) -> str | None:
    """Возвращает номер версии за ``alias`` или ``None``, если алиас не задан."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except Exception:
        return None


def promote(
    name: str,
    version: str | int,
    alias: str = CHAMPION,
    archive_previous: bool = True,
    tracking_uri: str | None = None,
) -> Promotion:
    """Переносит ``alias`` на ``version`` и помечает смещённую версию архивной.

    Две операции, и порядок важен. Сначала двигается алиас: именно он меняет
    то, что загрузит сервис. Тег ``archived`` — учёт для человека, поэтому если
    процесс упадёт между шагами, сервис всё равно получит рабочую модель, а
    устаревшим останется только тег, и ``promote`` можно просто повторить.

    Перенос на старую версию разрешён намеренно: откат — обычная операция.
    """
    client = client_for(tracking_uri) if tracking_uri else mlflow.MlflowClient()
    ensure_registered_model(client, name)

    target = str(version)
    # Проверяем, что версия существует, до того как трогать алиас.
    client.get_model_version(name, target)

    previous = current_alias_version(client, name, alias)
    client.set_registered_model_alias(name, alias, target)

    if archive_previous and previous is not None and previous != target:
        client.set_model_version_tag(name, previous, "archived", "true")
    client.set_model_version_tag(name, target, "archived", "false")
    client.set_model_version_tag(name, target, "promoted_to", alias)

    # В mlflow 2 здесь вызывали transition_model_version_stage, и сервер сам
    # архивировал прежнюю версию. У алиасов такого нет, поэтому архивный тег
    # ставится вручную.
    return Promotion(
        name=name,
        alias=alias,
        version=target,
        previous_version=previous,
    )


# Загрузка
# Сервису нужны только эти две функции. Обе идут через MLflow: артефакт
# скачивается в кеш и собирается заново средствами ``mlflow.pytorch``.


def load_by_alias(
    name: str, alias: str, tracking_uri: str | None = None
) -> RegressionMLP:
    """Загружает ``models:/<name>@<alias>`` как готовую к предсказанию модель.

    Возвращается настоящий :class:`mlops.model.RegressionMLP`, потому что
    формат mlflow хранит весь объект, а не набор весов: атрибут ``config``
    едет вместе с артефактом, и архитектуру не нужно восстанавливать отдельно.
    """
    allow_model_code_execution()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    model = _as_regression_mlp(mlflow.pytorch.load_model(f"models:/{name}@{alias}"))
    model.eval()
    return model


def load_by_version(
    name: str, version: str | int, tracking_uri: str | None = None
) -> RegressionMLP:
    """Загружает ``models:/<name>/<version>``; контракт как у :func:`load_by_alias`."""
    allow_model_code_execution()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    model = _as_regression_mlp(mlflow.pytorch.load_model(f"models:/{name}/{version}"))
    model.eval()
    return model


def _as_regression_mlp(loaded: Any) -> RegressionMLP:
    """Сужает нетипизированный результат MLflow и падает при несовпадении.

    ``mlflow.pytorch.load_model`` объявлен как ``Any``: формат может вернуть
    скриптованный модуль, модуль ``torch.export`` или обычный объект. Если
    запись в реестре — не наш класс, значит имя или алиас указывает на чужую
    модель, и лучше явная ошибка, чем ``AttributeError`` тремя уровнями ниже.
    """
    if not isinstance(loaded, RegressionMLP):
        raise TypeError(
            "expected an mlops.model.RegressionMLP from the registry, got "
            f"{type(loaded).__module__}.{type(loaded).__name__}"
        )
    return loaded


def predict_with_loaded(
    model: RegressionMLP, features: Sequence[Sequence[float]]
) -> list[float]:
    """Предсказывает загруженной из реестра моделью по общему контракту.

    Отдельная функция нужна, чтобы у сервиса была одна точка входа и проверка
    ширины строки из :func:`mlops.model.predict` не терялась при прямом вызове
    ``model(...)``.
    """
    return predict_rows(model, features)
