"""Общие фикстуры для тестов пайплайна.

Фикстуры образуют цепочку: params -> raw_csv -> dataset -> clean_dataset ->
splits -> scaled_splits -> trained_model. Тест запрашивает только нужное звено,
поэтому подготовка данных написана один раз, а каждый тест начинается из
известного состояния.

Два правила действуют для всего набора: всё происходит внутри ``tmp_path``, без
чтения рабочей папки и остатков прошлых прогонов, и никаких обращений в сеть.
Параметры в ``params`` уменьшены: 40 строк, ``noise=0.0`` и короткое обучение,
потому что цикл на torch стоит заметно дороже закрытой формулы.
"""

import csv
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from mlops.config import DEFAULT_PARAMS, Params
from mlops.data import (
    Dataset,
    Splits,
    StandardScaler,
    clean,
    load_csv,
    train_test_split,
)
from mlops.generate import generate_dataset
from mlops.model import ModelConfig, RegressionMLP, build_model, save_model


@pytest.fixture
def params(tmp_path: Path) -> Params:
    """Параметры с меньшим числом строк, без шума и с коротким обучением."""
    return {
        **DEFAULT_PARAMS,
        "n_samples": 40,
        "noise": 0.0,
        "epochs": 60,
    }


@pytest.fixture
def params_file(tmp_path: Path, params: Params) -> Path:
    """``params.yaml`` на диске для тестов, которым нужен файл конфигурации."""
    path = tmp_path / "params.yaml"
    lines = [f"{key}: {value}" for key, value in params.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def raw_csv(tmp_path: Path, params: Params) -> Path:
    """Настоящий CSV, записанный настоящей стадией generate.

    Здесь нет заглушки: тесты проверяют ровно тот формат, который создаёт
    пайплайн.
    """
    return generate_dataset(params, tmp_path / "data" / "raw.csv")


@pytest.fixture
def dataset(raw_csv: Path) -> Dataset:
    """Сгенерированный CSV, прочитанный в ``Dataset``."""
    return load_csv(raw_csv)


@pytest.fixture
def clean_dataset(dataset: Dataset) -> Dataset:
    """Очищенный набор данных — вход для разбиения и масштабирования."""
    return clean(dataset)


@pytest.fixture
def splits(clean_dataset: Dataset) -> Splits:
    """Разбиение на train и test с фиксированным seed, то есть воспроизводимое."""
    return train_test_split(clean_dataset, test_size=0.25, seed=7)


@pytest.fixture
def scaled_splits(splits: Splits) -> tuple[Splits, StandardScaler]:
    """Стандартизованные части выборки вместе с посчитавшим их масштабировщиком.

    Масштабировщик возвращается отдельно: одним тестам нужны его статистики,
    другим — только преобразованные данные.
    """
    scaler = StandardScaler.fit(splits.train)
    scaled = Splits(
        train=scaler.transform(splits.train),
        test=scaler.transform(splits.test),
    )
    return scaled, scaler


@pytest.fixture
def model_config() -> ModelConfig:
    """Маленькая архитектура под три синтетических признака."""
    return ModelConfig(n_features=3, hidden_sizes=(8,))


def _train_short(
    dataset: Dataset, config: ModelConfig, epochs: int, seed: int
) -> RegressionMLP:
    """Обучает небольшую сеть на одном наборе за несколько полных проходов."""
    model = build_model(config, seed)
    features = torch.tensor(dataset.features, dtype=torch.float32)
    targets = torch.tensor(dataset.targets, dtype=torch.float32).reshape(-1, 1)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = torch.nn.MSELoss()

    model.train()
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = loss_fn(model(features), targets)
        loss.backward()
        optimiser.step()
    model.eval()
    return model


@pytest.fixture
def trained_model(
    scaled_splits: tuple[Splits, StandardScaler],
    model_config: ModelConfig,
    params: Params,
) -> RegressionMLP:
    """Небольшая сеть после короткого детерминированного обучения.

    Модель строится один раз и передаётся через фикстуру, потому что обучение
    дороже остальной части теста. Сеть намеренно узкая: тесты проверяют
    контракт и способность выучить закон, а не качество на бенчмарке.
    """
    scaled, _ = scaled_splits
    return _train_short(scaled.train, model_config, params["epochs"], params["seed"])


@pytest.fixture
def model_file(tmp_path: Path, trained_model: RegressionMLP) -> Path:
    """Обученная модель, сохранённая в файл ``.pt``."""
    path = tmp_path / "model.pt"
    save_model(path, trained_model, trained_model.config)
    return path


@pytest.fixture
def pipeline_root(tmp_path: Path, params: Params) -> Path:
    """Папка, в которой лежит только ``params.yaml``.

    Этот путь передаётся в ``--root``, поэтому все артефакты создаются внутри
    ``tmp_path`` и репозиторий остаётся чистым.
    """
    root = tmp_path / "pipeline"
    root.mkdir()
    lines = [f"{key}: {value}" for key, value in params.items()]
    (root / "params.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def csv_writer() -> Callable[[Path, list[str], list[list[Any]]], Path]:
    """Фабрика, которая пишет CSV с произвольным заголовком и строками.

    Возвращается функция, а не путь: каждому негативному тесту нужен свой
    испорченный файл.
    """

    def write(path: Path, header: list[str], rows: list[list[Any]]) -> Path:
        """Пишет ``rows`` под ``header`` и возвращает путь."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    return write
