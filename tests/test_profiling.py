"""Тесты статистик данных, провенанса и новых артефактов пайплайна:
``stats.json``, ``dataset.json``, ``history.csv`` и ``predictions.csv``.

Проверяется, что статистики описывают настоящий набор данных, что файлы
действительно записывают стадии, что хеш совпадает с независимо посчитанным
md5 и что теги ``dataset.raw.*`` попадают в MLflow.
"""

import csv
import hashlib
import json
from pathlib import Path

import mlflow
import pytest

from mlops.cli import run_evaluate, run_generate, run_prepare, run_train
from mlops.config import Paths
from mlops.data import (
    Dataset,
    dataset_stats,
    load_csv,
    load_stats,
    save_stats,
)
from mlops.provenance import (
    dataset_fingerprint,
    file_fingerprint,
    load_fingerprint,
    md5_of_file,
    write_fingerprint,
)
from mlops.tracking import end_run, log_data_metadata, start_run

# Вспомогательные функции. Обычная функция, а не фикстура, чтобы каждый тест
# сам решал, нужен ему весь пайплайн или одна стадия.


def prepared_pipeline(root: Path) -> Paths:
    """Прогоняет generate и prepare и возвращает пути результата."""
    paths = Paths(root=root)
    run_generate(paths)
    run_prepare(paths)
    return paths


def sqlite_uri(root: Path) -> str:
    """Возвращает адрес локальной базы SQLite внутри ``root``."""
    return "sqlite:///" + (root / "mlflow.db").as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Читает CSV в список словарей, где ключи — заголовки колонок."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# Статистики набора данных: числа, по которым видно, правдоподобен ли запуск.


@pytest.mark.unit
def test_dataset_stats_describes_generated_dataset(clean_dataset: Dataset) -> None:
    stats = dataset_stats(clean_dataset)

    assert stats["n_rows"] == len(clean_dataset) == 40
    assert stats["n_features"] == clean_dataset.n_features == 3
    assert stats["n_duplicates"] == 0
    assert stats["n_missing"] == 0

    per_feature = stats["per_feature"]
    assert isinstance(per_feature, list) and len(per_feature) == 3
    assert [column["name"] for column in per_feature] == ["f0", "f1", "f2"]

    # Признаки генерируются равномерно на (-5, 5), поэтому границы и разброс
    # предсказуемы без повторного вывода формул генератора.
    for column in per_feature:
        low, high = column["min"], column["max"]
        assert low is not None and high is not None
        assert -5.0 <= low <= high <= 5.0
        assert isinstance(column["std"], float) and column["std"] > 0.0

    expected_target_mean = sum(clean_dataset.targets) / len(clean_dataset)
    assert stats["target_mean"] == pytest.approx(expected_target_mean)
    assert isinstance(stats["target_std"], float) and stats["target_std"] > 0.0


@pytest.mark.unit
def test_dataset_stats_counts_duplicates_and_missing() -> None:
    # Счётчики нужны, чтобы показать грязный исходный файл, поэтому именно
    # грязный файл и подаётся на вход.
    dataset = Dataset(
        features=[[1.0, 2.0], [1.0, 2.0], [float("nan"), 3.0], [4.0, 5.0]],
        targets=[1.0, 1.0, 2.0, 3.0],
        feature_names=["f0", "f1"],
    )
    stats = dataset_stats(dataset)
    assert stats["n_duplicates"] == 1
    assert stats["n_missing"] == 1
    assert stats["n_rows"] == 4


@pytest.mark.unit
def test_dataset_stats_handles_empty_column() -> None:
    # У столбца из одних NaN среднего нет; ``None`` оставляет JSON корректным,
    # в отличие от голого ``NaN``.
    dataset = Dataset(
        features=[[float("nan")], [float("nan")]],
        targets=[0.0, 1.0],
        feature_names=["f0"],
    )
    stats = dataset_stats(dataset)
    column = stats["per_feature"][0]
    assert column["mean"] is None and column["std"] is None
    assert stats["n_missing"] == 2


@pytest.mark.unit
def test_stats_roundtrip_through_json(tmp_path: Path, clean_dataset: Dataset) -> None:
    stats = dataset_stats(clean_dataset)
    path = tmp_path / "stats.json"
    save_stats(path, stats)

    restored = load_stats(path)
    # ``pytest.approx`` refuses nested mappings, so the scalars and the
    # per-feature block are compared in two steps.
    assert restored["n_rows"] == stats["n_rows"]
    assert restored["n_features"] == stats["n_features"]
    assert restored["n_duplicates"] == stats["n_duplicates"]
    assert restored["n_missing"] == stats["n_missing"]
    assert restored["target_mean"] == pytest.approx(stats["target_mean"])
    assert restored["target_std"] == pytest.approx(stats["target_std"])

    restored_features = restored["per_feature"]
    original_features = stats["per_feature"]
    assert isinstance(restored_features, list)
    assert isinstance(original_features, list)
    assert len(restored_features) == len(original_features)
    for actual, expected in zip(restored_features, original_features, strict=True):
        assert actual["name"] == expected["name"]
        for key in ("mean", "std", "min", "max"):
            assert actual[key] == pytest.approx(expected[key])


@pytest.mark.unit
def test_load_stats_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_stats(tmp_path / "missing.json")


# Побочные файлы стадий: артефакты должны появляться от работы стадий, а не от
# теста, который их воспроизводит.


@pytest.mark.integration
def test_prepare_stage_writes_stats(pipeline_root: Path) -> None:
    paths = prepared_pipeline(pipeline_root)

    assert paths.stats.exists()
    stats = load_stats(paths.stats)
    raw = load_csv(paths.raw)
    # Статистики описывают сырую таблицу, поэтому строк столько же, сколько
    # сгенерировал генератор.
    assert stats["n_rows"] == len(raw)
    assert stats["n_features"] == raw.n_features
    names = [column["name"] for column in stats["per_feature"]]
    assert names == raw.feature_names


@pytest.mark.integration
def test_prepare_stage_writes_dataset_fingerprint(pipeline_root: Path) -> None:
    paths = prepared_pipeline(pipeline_root)

    assert paths.dataset.exists()
    fingerprint = load_fingerprint(paths.dataset)
    assert fingerprint["name"] == "raw"
    assert fingerprint["n_rows"] == len(load_csv(paths.raw))
    assert fingerprint["md5"] == md5_of_file(paths.raw)


@pytest.mark.integration
def test_evaluate_stage_writes_predictions(pipeline_root: Path) -> None:
    paths = prepared_pipeline(pipeline_root)
    run_train(paths)
    run_evaluate(paths)

    rows = read_csv(paths.predictions)
    test = load_csv(paths.test)
    # По строке на объект теста, ничего не свёрнуто.
    assert len(rows) == len(test)
    for row, actual in zip(rows, test.targets, strict=True):
        assert float(row["actual"]) == pytest.approx(actual)
        assert float(row["residual"]) == pytest.approx(
            float(row["actual"]) - float(row["predicted"])
        )


@pytest.mark.integration
def test_train_stage_writes_flat_history_csv(pipeline_root: Path) -> None:
    paths = prepared_pipeline(pipeline_root)
    history = run_train(paths)

    rows = read_csv(paths.history_csv)
    # DVC строит график по строке на точку с колонкой ``epoch``.
    assert len(rows) == len(history["epochs"])
    assert list(rows[0]) == ["epoch", "train_loss", "val_loss", "r2"]

    on_disk = json.loads(paths.history.read_text(encoding="utf-8"))
    for row, record in zip(rows, on_disk["epochs"], strict=True):
        assert int(row["epoch"]) == record["epoch"]
        for key in ("train_loss", "val_loss", "r2"):
            assert float(row[key]) == pytest.approx(record[key])


# Провенанс: хеш должен быть хешем байтов и воспроизводиться независимо.


@pytest.mark.unit
def test_md5_of_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "payload.csv"
    path.write_bytes(b"f0,target\n1.0,2.0\n3.0,4.0\n")
    expected = hashlib.md5(path.read_bytes()).hexdigest()
    assert md5_of_file(path) == expected


@pytest.mark.unit
def test_dataset_fingerprint_shape(pipeline_root: Path) -> None:
    paths = prepared_pipeline(pipeline_root)
    fingerprint = dataset_fingerprint(paths)

    assert set(fingerprint) == {"name", "md5", "n_rows", "n_features"}
    assert fingerprint["md5"] == hashlib.md5(paths.raw.read_bytes()).hexdigest()
    assert fingerprint["n_rows"] == len(load_csv(paths.raw))


@pytest.mark.unit
def test_file_fingerprint_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        file_fingerprint(tmp_path / "missing.csv")


@pytest.mark.unit
def test_write_and_load_fingerprint(tmp_path: Path) -> None:
    payload = {"name": "raw", "md5": "abc", "n_rows": 3, "n_features": 2}
    path = write_fingerprint(tmp_path / "nested" / "dataset.json", payload)
    assert path.exists()
    assert load_fingerprint(path) == payload


@pytest.mark.unit
def test_load_fingerprint_rejects_non_object(tmp_path: Path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_fingerprint(path)


# Теги трекера: запуск записывает обе половины провенанса, хеш и форму.


@pytest.mark.slow
@pytest.mark.unit
def test_log_data_metadata_records_fingerprint_tags(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "dataset.json").write_text(
        json.dumps({"name": "raw", "md5": "abc123", "n_rows": 200, "n_features": 3}),
        encoding="utf-8",
    )

    uri = sqlite_uri(tmp_path)
    context = start_run("fingerprint-tags", uri)
    try:
        log_data_metadata(tmp_path)
    finally:
        end_run()

    tags = mlflow.MlflowClient(uri).get_run(context.run_id).data.tags
    assert tags["dataset.raw.md5"] == "abc123"
    assert tags["dataset.raw.n_rows"] == "200"
    assert tags["dataset.raw.n_features"] == "3"


@pytest.mark.slow
@pytest.mark.unit
def test_log_data_metadata_skips_corrupt_fingerprint(tmp_path: Path) -> None:
    # Битый файл метаданных не должен превращать готовый запуск в падение:
    # теги — дополнение, а не обязательство пайплайна.
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "dataset.json").write_text("{not json", encoding="utf-8")

    uri = sqlite_uri(tmp_path)
    context = start_run("corrupt-fingerprint", uri)
    try:
        log_data_metadata(tmp_path)
    finally:
        end_run()

    tags = mlflow.MlflowClient(uri).get_run(context.run_id).data.tags
    assert "dataset.raw.md5" not in tags
