"""Проверки реестра, которые падают с понятным текстом, а не с трейсбеком.

Загрузка ``models:/<name>@<alias>`` для алиаса, которого нет, падает глубоко
внутри MLflow. Команды реестра в CLI поэтому сначала проверяют алиас или
версию через эти функции и превращают ответ сервера в короткую ошибку.

Алиас — отдельный объект, которого может просто не быть, поэтому опечатку
надо проверять явно, и проверка живёт здесь.
"""

from __future__ import annotations

import mlflow

from mlops.registry import client_for, normalise_version


def require_alias(name: str, alias: str, tracking_uri: str | None = None) -> str:
    """Возвращает версию за ``alias`` или бросает :class:`LookupError`.

    В сообщении остаётся формулировка MLflow, чтобы его можно было искать
    поиском, и добавляются два нужных человеку факта: какие алиасы вообще есть
    и как создать недостающий.
    """
    client = client_for(tracking_uri) if tracking_uri else mlflow.MlflowClient()
    try:
        version = normalise_version(client.get_model_version_by_alias(name, alias))
    except Exception as exc:  # хранилище кидает RestException или MlflowException
        available = _known_aliases(client, name)
        hint = (
            f"available aliases: {', '.join(f'@{item}' for item in available)}"
            if available
            else "no aliases are set yet"
        )
        raise LookupError(
            f"alias @{alias} does not exist on {name!r} ({hint}). "
            f"Publish it with `promote --version N --alias {alias}`. "
            f"MLflow said: {exc}"
        ) from exc
    return str(version.version)


def require_version(name: str, version: str, tracking_uri: str | None = None) -> str:
    """Возвращает ``version`` без изменений или бросает :class:`LookupError`."""
    client = client_for(tracking_uri) if tracking_uri else mlflow.MlflowClient()
    try:
        found = client.get_model_version(name, str(version))
    except Exception as exc:
        found_versions = client.search_model_versions(f"name='{name}'")
        known = sorted(str(item.version) for item in found_versions)
        hint = f"known versions: {', '.join(known)}" if known else "no versions"
        raise LookupError(
            f"version {version} does not exist on {name!r} ({hint}). MLflow said: {exc}"
        ) from exc
    return str(found.version)


def _known_aliases(client: mlflow.MlflowClient, name: str) -> list[str]:
    """Список алиасов, пустой если нет и самой модели."""
    try:
        return sorted(client.get_registered_model(name).aliases)
    except Exception:
        return []
