"""Тонкая типизированная обёртка над той частью MLflow, которая нужна проекту.

Модуль ничего не делает при импорте и не ходит в сеть сам по себе: адрес
хранилища передаётся аргументом, поэтому тесты могут направить MLflow на
временную SQLite-базу и работать без сервера. Обучение о MLflow тоже не знает:
все вызовы трекера живут в :mod:`mlops.experiment`, а сюда попадает только
подкоманда ``track``.

Параметры записываются под теми же именами, что и в ``params.yaml``, чтобы
интерфейс MLflow и параметры DVC можно было сравнивать без перевода.
"""

import json
import os
import socket
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import mlflow
import yaml

if TYPE_CHECKING:
    # Только для аннотаций: ``mlops.model`` тянет torch, и импорт на уровне
    # модуля заставил бы платить за него каждого, кто просто пишет в трекер.
    # Функции ниже получают эти объекты аргументами и сами их не создают.
    from mlops.model import ModelConfig, RegressionMLP

DEFAULT_TRACKING_URI = "http://127.0.0.1:5000"

#: Файлы данных, чьи хеши из ``dvc.lock`` стоит записать как теги.
TRACKED_DATA_FILES = {
    "data/raw.csv": "data.raw.md5",
    "data/train.csv": "data.train.md5",
    "data/test.csv": "data.test.md5",
}


def resolve_tracking_uri(explicit: str | None) -> str:
    """Возвращает адрес хранилища: из аргумента, окружения или по умолчанию.

    Порядок такой: явный аргумент, затем ``MLFLOW_TRACKING_URI``, затем
    :data:`DEFAULT_TRACKING_URI`. Переменная окружения та же, что читает CLI
    MLflow, поэтому настроенной оболочке флаг не нужен.
    """
    if explicit:
        return explicit
    env_uri = _env_tracking_uri()
    if env_uri:
        return env_uri
    return DEFAULT_TRACKING_URI


def _env_tracking_uri() -> str | None:
    """Читает ``MLFLOW_TRACKING_URI`` при вызове, чтобы тесты могли его менять."""
    value = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    return value or None


@dataclass(frozen=True)
class RunContext:
    """Идентификаторы одного запуска и ссылка на него в интерфейсе.

    ``experiment_id`` — внутренний номер эксперимента в MLflow, он нужен только
    для сборки ссылки; остальные поля понятны человеку и не меняются.
    """

    experiment: str
    run_id: str
    tracking_uri: str
    experiment_id: str = ""

    @property
    def url(self) -> str:
        """Ссылка для браузера, а не стабильный интерфейс MLflow.

        Маршруты интерфейса — деталь фронтенда, поэтому строку стоит только
        скопировать в браузер рядом с напечатанным id запуска.
        """
        base = self.tracking_uri.rstrip("/")
        return f"{base}/#/experiments/{self.experiment_id}/runs/{self.run_id}"


def ensure_tracking_server(tracking_uri: str) -> None:
    """Сразу падает с понятным текстом, если хранилище недоступно.

    HTTP-сервер проверяется коротким TCP-соединением до того, как MLflow
    начнёт работу: его REST-клиент повторяет попытки несколько минут, и
    опечатка в адресе выглядела бы как зависание. Локальные хранилища
    (``sqlite://``, ``file:``, обычная папка) не проверяются: они либо
    открываются мгновенно, либо сразу сообщают свою ошибку.
    """
    _probe_http(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    try:
        client.search_experiments(max_results=1)
    except Exception as exc:  # mlflow кидает разные типы в зависимости от бэкенда
        raise RuntimeError(_unreachable_message(tracking_uri, exc)) from exc


def _probe_http(tracking_uri: str) -> None:
    """Немедленно падает, если HTTP(S)-хранилище не принимает соединение."""
    parts = urlparse(tracking_uri)
    if parts.scheme not in {"http", "https"}:
        return
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=3):
            return
    except OSError as exc:
        raise RuntimeError(_unreachable_message(tracking_uri, exc)) from exc


def _unreachable_message(tracking_uri: str, error: object) -> str:
    """Собирает единственное сообщение, нужное при остановленном хранилище."""
    return (
        f"MLflow tracking store is unreachable at {tracking_uri!r}. "
        "Start a server, e.g. `uv run mlflow server --host 127.0.0.1 "
        "--port 5000 --backend-store-uri sqlite:///mlflow.db "
        "--default-artifact-root ./mlruns`, or pass --tracking-uri "
        f"pointing at a reachable store. Original error: {error}"
    )


def start_run(
    experiment: str,
    tracking_uri: str,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
) -> RunContext:
    """Направляет MLflow на ``tracking_uri`` и открывает запуск в эксперименте.

    Эксперимент создаётся при первом использовании. Если хранилище не отвечает,
    поднимается :class:`RuntimeError` с готовой командой запуска сервера, чтобы
    CLI падал до обучения, а не в его середине.
    """
    # При закрытии запуска MLflow печатает баннер с emoji. На консоли Windows в
    # cp1251 эта запись падает с UnicodeEncodeError уже после успешного
    # обучения, поэтому баннер отключён, а ссылку CLI печатает сама.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "1")

    mlflow.set_tracking_uri(tracking_uri)
    ensure_tracking_server(tracking_uri)

    experiment_obj = mlflow.set_experiment(experiment)
    experiment_id = str(getattr(experiment_obj, "experiment_id", "") or "")
    active = mlflow.start_run(run_name=run_name, tags=tags)
    return RunContext(
        experiment=experiment,
        run_id=active.info.run_id,
        tracking_uri=tracking_uri,
        experiment_id=experiment_id,
    )


def log_params_dict(params: dict[str, Any]) -> None:
    """Пишет параметры пайплайна под их именами из ``params.yaml``.

    ``hidden_sizes`` разворачивается в строку ``"16,16"``: список MLflow
    принимает, но в таблице сравнения он показывается одной непонятной ячейкой.
    """
    flat: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, list):
            flat[key] = ",".join(str(item) for item in value)
        else:
            flat[key] = value
    mlflow.log_params(flat)


def log_history(history: dict[str, Any]) -> None:
    """Пишет кривую обучения, по точке на эпоху, и затем итоговые значения.

    У поточечных метрик остаются обычные имена (``train_loss``, ``val_loss``,
    ``r2``), чтобы график можно было сравнивать между запусками. Итоги идут под
    именами ``final_*``: то же имя без номера шага добавило бы 301-ю точку на
    нулевой шаг и испортило бы график.
    """
    records: list[dict[str, Any]] = history.get("epochs") or []
    for record in records:
        step = int(record["epoch"])
        mlflow.log_metric("train_loss", float(record["train_loss"]), step=step)
        mlflow.log_metric("val_loss", float(record["val_loss"]), step=step)
        mlflow.log_metric("r2", float(record["r2"]), step=step)

    final: dict[str, Any] = history.get("final") or {}
    if final:
        mlflow.log_metrics(
            {
                "final_train_loss": float(final["train_loss"]),
                "final_val_loss": float(final["val_loss"]),
                "final_r2": float(final["r2"]),
            }
        )


def log_test_metrics(metrics: dict[str, float]) -> None:
    """Пишет метрики evaluate-стадии без номера шага.

    Префикс ``test_`` отделяет их от поточечного ``r2`` на валидации, чтобы в
    интерфейсе под одним именем не смешивались две разные величины.
    """
    prefixed = {f"test_{name}": float(value) for name, value in metrics.items()}
    mlflow.log_metrics(prefixed)


def log_git_metadata(root: Path) -> None:
    """Пишет коммит, ветку и признак грязного дерева; без git молчит."""
    commit = _git(root, "rev-parse", "HEAD")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(root, "status", "--porcelain")

    tags: dict[str, str] = {}
    if commit:
        tags["git.commit"] = commit
    if branch:
        tags["git.branch"] = branch
    if status is not None:
        tags["git.dirty"] = "true" if status else "false"
    if tags:
        mlflow.set_tags(tags)


def _git(root: Path, *args: str) -> str | None:
    """Выполняет команду git только на чтение; ``None``, если git не ответил."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, FileNotFoundError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def log_data_metadata(root: Path) -> None:
    """Пишет md5-хеши файлов данных и их форму в теги запуска.

    ``dvc.lock`` хранит хеш для каждого выхода стадии, поэтому достаточно
    пройти по всем стадиям один раз. Отсутствие lock-файла не ошибка: значит,
    ``dvc repro`` ещё не запускали и записывать нечего. Хеш отвечает на вопрос
    «те же ли это байты», а число строк и колонок из ``data/dataset.json`` —
    «тот же ли это объём»: по одному хешу через полгода не понять, было в
    файле двадцать строк или двести тысяч.
    """
    lock_path = root / "dvc.lock"
    tags: dict[str, str] = {}
    if lock_path.exists():
        with lock_path.open(encoding="utf-8") as handle:
            lock: Any = yaml.safe_load(handle)
        if isinstance(lock, dict):
            hashes = _collect_hashes(lock.get("stages") or {})
            tags.update(
                {
                    tag: hashes[path]
                    for path, tag in TRACKED_DATA_FILES.items()
                    if path in hashes
                }
            )

    tags.update(_fingerprint_tags(root))
    if tags:
        mlflow.set_tags(tags)


def _fingerprint_tags(root: Path) -> dict[str, str]:
    """Превращает ``data/dataset.json`` в теги ``dataset.<name>.<field>``.

    Файл пишет стадия prepare, поэтому он есть ровно тогда, когда пайплайн
    действительно прогоняли. Любая проблема — нет файла, битый JSON, не
    словарь внутри — приводит к пропуску, а не к ошибке: метаданные трекера
    не должны ломать успешное обучение.
    """
    path = root / "data" / "dataset.json"
    if not path.exists():
        return {}
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}

    name = str(payload.get("name") or "raw")
    tags: dict[str, str] = {}
    if payload.get("md5"):
        tags[f"dataset.{name}.md5"] = str(payload["md5"])
    for field in ("n_rows", "n_features"):
        value = payload.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            tags[f"dataset.{name}.{field}"] = str(int(value))
    return tags


def _collect_hashes(stages: dict[str, Any]) -> dict[str, str]:
    """Разворачивает ``stages -> outs -> {path, md5}`` в словарь ``{path: md5}``."""
    hashes: dict[str, str] = {}
    for stage in stages.values():
        for output in (stage or {}).get("outs", []):
            path = output.get("path")
            md5 = output.get("md5")
            if path and md5:
                hashes[str(path).replace("\\", "/")] = str(md5)
    return hashes


def log_artifacts(paths: list[Path]) -> None:
    """Загружает артефакты, которые существуют, и молча пропускает остальные."""
    for path in paths:
        if path.exists():
            mlflow.log_artifact(str(path))


def log_torch_model(
    model: "RegressionMLP",
    n_features: int,
    artifact_path: str = "model",
) -> None:
    """Кладёт модель в запуск в том формате, который читает реестр.

    В mlflow 3 ``mlflow.pytorch.log_model`` создаёт отдельную сущность Logged
    Model и не оставляет каталога ``model/`` внутри запуска, поэтому
    ``runs:/<run_id>/model`` не находит файл и регистрация версии падает.
    ``save_model`` с последующим ``log_artifacts`` пишет те же файлы формата
    обычным артефактом запуска.

    ``input_example`` — одна строка DataFrame, по ней записывается сигнатура:
    три числа на входе, одно на выходе. ``serialization_format="pickle"``
    указан явно, потому что формат по умолчанию ``pt2`` теряет атрибут
    ``config``, от которого зависит :func:`mlops.model.load_model`.
    """
    import pandas as pd

    columns = [f"f{index}" for index in range(n_features)]
    example = pd.DataFrame([[0.0] * n_features], columns=columns)
    with tempfile.TemporaryDirectory() as staging:
        mlflow.pytorch.save_model(
            model,
            staging,
            input_example=example,
            serialization_format="pickle",
            # Артефакт распаковывается в ``mlops.model.RegressionMLP``, поэтому
            # сервисному окружению нужен не только torch, но и этот проект.
            pip_requirements=["torch", "mlops-basic-terenteva"],
        )
        mlflow.log_artifacts(staging, artifact_path)


def log_model_config(config: "ModelConfig", parameter_count: int) -> None:
    """Записывает архитектуру тегами запуска, рядом с параметрами.

    Параметры описывают задание на обучение, а эти теги описывают артефакт:
    ``hidden_sizes`` говорит, что просили, ``model.hidden_sizes`` — что
    действительно сохранили.
    """
    hidden = ",".join(str(size) for size in config.hidden_sizes)
    mlflow.set_tags(
        {
            "model.class": "RegressionMLP",
            "model.n_features": str(config.n_features),
            "model.hidden_sizes": hidden,
            "model.parameters": str(parameter_count),
            "model.serialization_format": "pickle",
        }
    )


def log_text_artifact(name: str, text: str) -> None:
    """Загружает ``text`` как файл, не оставляя его в репозитории.

    Временная папка нужна намеренно: файл рядом с моделью либо попадал бы в
    ``git status``, либо требовал отдельного правила в ``.gitignore``.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / name
        path.write_text(text, encoding="utf-8")
        mlflow.log_artifact(str(path))


def end_run(status: str = "FINISHED") -> None:
    """Закрывает активный запуск с указанным итоговым статусом."""
    mlflow.end_run(status=status)
