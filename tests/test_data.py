"""Тесты блока данных: чтение, очистка, разбиение, масштабирование.

Этот слой стоит между генератором и моделью. Он читает CSV, убирает мусор,
делит выборку и стандартизует признаки. Ошибка здесь не видна во время работы,
но портит и обучение, и оценку, поэтому покрытие у блока самое подробное.
"""

import pytest

from mlops.data import (
    Dataset,
    StandardScaler,
    clean,
    load_csv,
    load_scaler,
    save_scaler,
    train_test_split,
    write_dataset,
)


@pytest.mark.unit
def test_load_csv_reads_generated_file(dataset: Dataset) -> None:
    # В фикстуре 40 строк и три признака f0..f2, взятые из заголовка CSV.
    assert len(dataset) == 40
    assert dataset.n_features == 3
    assert dataset.feature_names == ["f0", "f1", "f2"]


@pytest.mark.unit
def test_load_csv_missing_file(tmp_path) -> None:
    # Отсутствующий файл должен давать ошибку, а не пустой набор, который
    # сломается намного позже внутри модели.
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


@pytest.mark.unit
def test_load_csv_rejects_unknown_target(tmp_path, csv_writer) -> None:
    # Если целевой колонки нет, учиться не на чем, поэтому чтение
    # останавливается сразу.
    path = csv_writer(tmp_path / "x.csv", ["f0", "y"], [[1.0, 2.0]])
    with pytest.raises(ValueError, match="target column not found"):
        load_csv(path, target_column="target")


@pytest.mark.unit
def test_load_csv_rejects_short_row(tmp_path, csv_writer) -> None:
    # Обрезанная строка не должна молча стать строкой с другим числом
    # признаков; в тексте ошибки сказано, сколько ожидалось.
    path = csv_writer(tmp_path / "x.csv", ["f0", "target"], [[1.0]])
    with pytest.raises(ValueError, match="expected 2"):
        load_csv(path)


@pytest.mark.unit
def test_load_csv_rejects_header_only(tmp_path, csv_writer) -> None:
    # Таблица без строк данных бесполезна для обучения.
    path = csv_writer(tmp_path / "x.csv", ["f0", "target"], [])
    with pytest.raises(ValueError, match="at least one row"):
        load_csv(path)


@pytest.mark.unit
def test_clean_removes_duplicates() -> None:
    # Две одинаковые строки схлопываются в одну, уникальная остаётся.
    dataset = Dataset(
        features=[[1.0], [1.0], [2.0]],
        targets=[1.0, 1.0, 2.0],
        feature_names=["f0"],
    )
    cleaned = clean(dataset)
    assert len(cleaned) == 2


@pytest.mark.unit
def test_clean_removes_nan_rows() -> None:
    # Строка с NaN удаляется, а корректная остаётся нетронутой.
    dataset = Dataset(
        features=[[float("nan")], [2.0]],
        targets=[1.0, 2.0],
        feature_names=["f0"],
    )
    cleaned = clean(dataset)
    assert len(cleaned) == 1
    assert cleaned.features == [[2.0]]


@pytest.mark.unit
def test_clean_rejects_empty_dataset() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        clean(Dataset(features=[], targets=[], feature_names=[]))


@pytest.mark.unit
def test_clean_rejects_all_rows_dropped() -> None:
    # Если очистка удалила всё, ошибка должна случиться здесь, а не обрушить
    # следующую стадию невнятным исключением.
    dataset = Dataset(
        features=[[float("nan")]],
        targets=[1.0],
        feature_names=["f0"],
    )
    with pytest.raises(ValueError, match="no rows left"):
        clean(dataset)


@pytest.mark.unit
@pytest.mark.parametrize("test_size", [0.0, 1.0, -0.1, 1.5])
def test_split_rejects_bad_test_size(clean_dataset: Dataset, test_size: float) -> None:
    # Границы не входят в допустимый диапазон: 0 и 1 неверны, как и
    # отрицательные значения и всё больше единицы.
    with pytest.raises(ValueError, match="between 0 and 1"):
        train_test_split(clean_dataset, test_size=test_size, seed=1)


@pytest.mark.unit
def test_split_rejects_single_row() -> None:
    # Одной строки не хватает, чтобы заполнить обе части.
    dataset = Dataset(features=[[1.0]], targets=[1.0], feature_names=["f0"])
    with pytest.raises(ValueError, match="at least two rows"):
        train_test_split(dataset, test_size=0.5, seed=1)


@pytest.mark.unit
@pytest.mark.parametrize("test_size", [0.1, 0.25, 0.5])
def test_split_sizes(clean_dataset: Dataset, test_size: float) -> None:
    # Ни одна строка не теряется и не дублируется, а тестовая часть равна
    # round(n * test_size) и не бывает меньше одной строки.
    splits = train_test_split(clean_dataset, test_size=test_size, seed=3)
    total = len(splits.train) + len(splits.test)
    assert total == len(clean_dataset)
    assert len(splits.test) == max(1, round(len(clean_dataset) * test_size))


@pytest.mark.unit
def test_split_is_deterministic(clean_dataset: Dataset) -> None:
    # Один seed даёт одно и то же разбиение — на этом держится
    # воспроизводимость пайплайна DVC.
    first = train_test_split(clean_dataset, test_size=0.25, seed=5)
    second = train_test_split(clean_dataset, test_size=0.25, seed=5)
    assert first.train.features == second.train.features
    assert first.test.features == second.test.features


@pytest.mark.unit
def test_split_differs_for_different_seeds(clean_dataset: Dataset) -> None:
    # Seed должен реально использоваться, а не игнорироваться.
    first = train_test_split(clean_dataset, test_size=0.25, seed=5)
    second = train_test_split(clean_dataset, test_size=0.25, seed=6)
    assert first.train.features != second.train.features


@pytest.mark.unit
def test_scaler_fit_produces_zero_mean_unit_std(splits) -> None:
    # Основное свойство: после преобразования среднее равно 0, дисперсия 1.
    scaler = StandardScaler.fit(splits.train)
    scaled = scaler.transform(splits.train)
    for column in range(scaled.n_features):
        values = [row[column] for row in scaled.features]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        assert mean == pytest.approx(0.0, abs=1e-9)
        assert variance == pytest.approx(1.0, abs=1e-9)


@pytest.mark.unit
def test_scaler_handles_constant_column() -> None:
    # У постоянного признака нулевое отклонение. Делить на него нельзя,
    # поэтому подставляется 1.0, и все значения становятся нулями.
    dataset = Dataset(
        features=[[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]],
        targets=[0.0, 1.0, 2.0],
        feature_names=["f0", "f1"],
    )
    scaler = StandardScaler.fit(dataset)
    assert scaler.stds[0] == 1.0
    scaled = scaler.transform(dataset)
    assert [row[0] for row in scaled.features] == [0.0, 0.0, 0.0]


@pytest.mark.unit
def test_scaler_rejects_empty_dataset() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        StandardScaler.fit(Dataset(features=[], targets=[], feature_names=[]))


@pytest.mark.unit
def test_scaler_rejects_feature_mismatch(splits) -> None:
    # Масштабировщик с другим числом признаков означает, что артефакты из
    # разных прогонов, и это не должно пройти незамеченным.
    scaler = StandardScaler(means=[0.0], stds=[1.0])
    with pytest.raises(ValueError, match="does not match the scaler"):
        scaler.transform(splits.train)


@pytest.mark.unit
def test_scaler_roundtrip(tmp_path, splits) -> None:
    # Сохранение и чтение должны точно сохранять статистики, иначе стадии
    # train и evaluate разойдутся в масштабировании.
    scaler = StandardScaler.fit(splits.train)
    path = tmp_path / "scaler.json"
    save_scaler(path, scaler)
    restored = load_scaler(path)
    assert restored.means == pytest.approx(scaler.means)
    assert restored.stds == pytest.approx(scaler.stds)


@pytest.mark.unit
def test_load_scaler_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_scaler(tmp_path / "missing.json")


@pytest.mark.unit
def test_scaler_from_dict_validates_length() -> None:
    # Испорченный JSON не должен дать масштабировщик с разной длиной списков.
    with pytest.raises(ValueError, match="same length"):
        StandardScaler.from_dict({"means": [0.0, 1.0], "stds": [1.0]})


@pytest.mark.unit
def test_write_dataset_roundtrip(tmp_path, clean_dataset: Dataset) -> None:
    # То, что пайплайн записывает, должен уметь прочитать он же.
    path = tmp_path / "out.csv"
    write_dataset(path, clean_dataset)
    restored = load_csv(path)
    assert len(restored) == len(clean_dataset)
    assert restored.feature_names == clean_dataset.feature_names
