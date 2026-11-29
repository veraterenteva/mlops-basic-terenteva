"""Тесты обёртки над реестром моделей, без сервера.

Каждый тест пишет во временную SQLite-базу и во временный каталог артефактов
внутри ``tmp_path``. Работающий сервер на ``127.0.0.1:5000`` здесь не
используется: иначе каждый прогон ``pytest`` добавлял бы версии в общую
историю. Изоляция держится на имени модели: у каждого теста своё имя, и
нумерация версий начинается с 1 заново.

``mlflow.pytorch.save_model`` работает по-настоящему, но без сети: модель
сохраняется в локальный каталог и прикрепляется к локальной базе.
"""

from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from mlops.cli import main, parse_features
from mlops.exceptions import require_alias, require_version
from mlops.model import ModelConfig, RegressionMLP, build_model, predict
from mlops.registry import (
    CHALLENGER,
    CHAMPION,
    Promotion,
    allow_model_code_execution,
    build_description,
    client_for,
    current_alias_version,
    delete_alias,
    ensure_registered_model,
    find_run_by_name,
    get_version_by_alias,
    list_versions,
    load_by_alias,
    load_by_version,
    predict_with_loaded,
    promote,
    register_from_run,
    run_facts,
    set_alias,
)

N_FEATURES = 3
ROWS: list[list[float]] = [[1.0, -2.0, 3.0]]


# Хранилище и артефакты
# Одна база и одна сохранённая модель на всю сессию, имена моделей разные у
# каждого теста. Каталог артефактов задан через ``as_uri()``: в Windows путь
# ``C:\\...`` без схемы разбирается как URI, где схема — имя диска.


@pytest.fixture(scope="session")
def tracking_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Локальная база SQLite, общая на всю сессию."""
    root = tmp_path_factory.mktemp("registry-store")
    return "sqlite:///" + (root / "mlflow.db").as_posix()


@pytest.fixture(scope="session")
def experiment_id(tracking_uri: str, tmp_path_factory: pytest.TempPathFactory) -> str:
    """Настоящий эксперимент, артефакты которого лежат во временном каталоге."""
    artifacts = tmp_path_factory.mktemp("registry-artifacts")
    client = client_for(tracking_uri)
    return client.create_experiment(
        "registry-tests", artifact_location=artifacts.as_uri()
    )


@pytest.fixture(scope="session")
def saved_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Сохраняет модель в формате mlflow один раз на всю сессию.

    ``mlflow.pytorch.save_model`` — самая медленная часть набора, а артефакт
    неизменяемый, поэтому собирать его в каждом тесте незачем.
    """
    allow_model_code_execution()
    model = build_model(ModelConfig(n_features=N_FEATURES, hidden_sizes=(4,)), seed=7)
    model.eval()
    example = pd.DataFrame([[0.0] * N_FEATURES], columns=["f0", "f1", "f2"])
    staging = tmp_path_factory.mktemp("saved-model")
    mlflow.pytorch.save_model(
        model,
        str(staging),
        input_example=example,
        serialization_format="pickle",
        # Зафиксировано, чтобы тест не ходил за пакетами в сеть.
        pip_requirements=["torch", "mlops-basic-terenteva"],
    )
    return staging


@pytest.fixture
def model_name(request: pytest.FixtureRequest) -> str:
    """Имя модели, уникальное для этого теста.

    Нумерация версий идёт по имени, поэтому новое имя даёт тесту чистые
    версии 1 и 2 без пересборки базы.
    """
    safe = "".join(char if char.isalnum() else "-" for char in request.node.name)
    return f"test-mlp-{safe}"[:120]


@pytest.fixture
def tiny_model() -> RegressionMLP:
    """Сеть 3 -> 4 -> 1: для проверки равенства хватает одного скрытого слоя."""
    model = build_model(ModelConfig(n_features=N_FEATURES, hidden_sizes=(4,)), seed=7)
    model.eval()
    return model


# Вспомогательные функции


def attach_saved_model(run_id: str, tracking_uri: str, source: Path) -> None:
    """Прикрепляет готовый каталог формата mlflow к ``run_id`` как ``model/``.

    Повторяет :func:`mlops.tracking.log_torch_model`, поэтому тесты видят ту же
    форму артефакта, что и настоящая регистрация.
    """
    client_for(tracking_uri).log_artifacts(run_id, str(source), "model")


def make_run(
    tracking_uri: str,
    experiment_id: str,
    name: str,
    r2: float,
    hidden_sizes: str = "4",
    saved_model: Path | None = None,
    commit: str = "0123456789abcdef",
) -> str:
    """Создаёт завершённый запуск с метриками, параметрами и тегами."""
    mlflow.set_tracking_uri(tracking_uri)
    with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
        mlflow.log_params({"hidden_sizes": hidden_sizes, "epochs": "10"})
        mlflow.log_metric("test_r2", r2)
        mlflow.log_metric("test_mse", 0.25)
        mlflow.set_tags(
            {
                "git.commit": commit,
                "git.branch": "test-branch",
                "data.raw.md5": "deadbeefcafe1234",
                "dataset.raw.n_rows": "40",
            }
        )
        run_id = run.info.run_id
    if saved_model is not None:
        attach_saved_model(run_id, tracking_uri, saved_model)
    return run_id


@pytest.fixture
def two_versions(
    tracking_uri: str,
    experiment_id: str,
    saved_model_dir: Path,
    model_name: str,
) -> dict[str, Any]:
    """Две версии одного артефакта, алиасы пока не назначены."""
    v1_run = make_run(
        tracking_uri, experiment_id, f"{model_name}-v1", 0.91, "4", saved_model_dir
    )
    v2_run = make_run(
        tracking_uri, experiment_id, f"{model_name}-v2", 0.83, "4", saved_model_dir
    )
    v1 = register_from_run(
        v1_run, "model", model_name, "v1 by tests", tracking_uri=tracking_uri
    )
    v2 = register_from_run(
        v2_run, "model", model_name, "v2 by tests", tracking_uri=tracking_uri
    )
    return {
        "uri": tracking_uri,
        "name": model_name,
        "v1": v1,
        "v2": v2,
        "v1_run": v1_run,
        "v2_run": v2_run,
    }


# Регистрация
# Сделанный вручную запуск становится версией 1, и в описании есть всё, что
# нужно человеку через полгода.


@pytest.mark.slow
@pytest.mark.integration
def test_registering_a_run_creates_version_one_with_a_rich_description(
    tracking_uri: str,
    experiment_id: str,
    saved_model_dir: Path,
    model_name: str,
) -> None:
    run_id = make_run(
        tracking_uri,
        experiment_id,
        f"{model_name}-run",
        0.99188,
        "16,16",
        saved_model_dir,
    )

    client = client_for(tracking_uri)
    facts = run_facts(client, run_id)
    description = build_description(
        version_source=f"runs:/{run_id}/model",
        params=facts["params"],
        metrics=facts["metrics"],
        tags=facts["tags"],
    )
    version = register_from_run(
        run_id, "model", model_name, description, tracking_uri=tracking_uri
    )

    assert version.version == "1"
    assert version.status == "READY"
    # В типе сущности ``description`` необязательно; здесь важно, что
    # регистрация его записала, поэтому ``None`` считается провалом.
    description = client.get_model_version(model_name, "1").description or ""
    for expected in (
        "hidden_sizes=[16,16]",
        "epochs=10",
        "r2=0.991880",
        "0123456789ab",
        "deadbeefcafe1234",
    ):
        assert expected in description, expected
    assert [item.version for item in list_versions(model_name, tracking_uri)] == ["1"]


@pytest.mark.unit
def test_description_reports_missing_facts_as_unknown() -> None:
    """Запуск без ``test_r2`` всё равно должен давать читаемый текст."""
    text = build_description(
        version_source="runs:/abc/model",
        params={"hidden_sizes": "4"},
        metrics={},
        tags={},
    )
    assert "test r2=unknown" in text
    assert "git commit unknown" in text
    assert "data/raw.csv md5 unknown" in text


@pytest.mark.unit
def test_description_contains_r2_and_git_commit() -> None:
    text = build_description(
        version_source="runs:/abc/model",
        params={"hidden_sizes": "8,8", "epochs": "300", "learning_rate": "0.05"},
        metrics={"test_r2": 0.99188, "test_mse": 0.44},
        tags={"git.commit": "abcdef1234567", "git.branch": "main"},
    )
    assert "r2=0.991880" in text
    assert "mse=0.440000" in text
    assert "abcdef123456" in text
    assert "main" in text
    assert "learning_rate=0.05" in text


@pytest.mark.unit
def test_find_run_by_name_prefers_the_newest_match(
    tracking_uri: str, experiment_id: str, model_name: str
) -> None:
    first = make_run(tracking_uri, experiment_id, model_name, 0.5)
    second = make_run(tracking_uri, experiment_id, model_name, 0.6)

    found = find_run_by_name(client_for(tracking_uri), "registry-tests", model_name)
    assert found == second
    assert found != first


@pytest.mark.unit
def test_find_run_by_name_reports_a_missing_run(
    tracking_uri: str, experiment_id: str
) -> None:
    client = client_for(tracking_uri)
    with pytest.raises(LookupError, match="no run named"):
        find_run_by_name(client, "registry-tests", "absent-run")
    with pytest.raises(LookupError, match="experiment not found"):
        find_run_by_name(client, "no-such-experiment", "absent-run")


@pytest.mark.unit
def test_ensure_registered_model_is_idempotent(
    tracking_uri: str, model_name: str
) -> None:
    client = client_for(tracking_uri)
    ensure_registered_model(client, model_name)
    ensure_registered_model(client, model_name)

    assert client.get_registered_model(model_name).name == model_name


# Алиасы
# Алиас читается обратно, а его перенос не меняет статус самих версий — в этом
# и отличие от устаревших стадий.


@pytest.mark.integration
def test_set_alias_and_get_version_by_alias_roundtrip(
    two_versions: dict[str, Any],
) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    client = client_for(uri)
    set_alias(client, name, CHAMPION, two_versions["v1"].version)

    resolved = get_version_by_alias(name, CHAMPION, uri)

    assert resolved.version == "1"
    assert CHAMPION in client.get_model_version(name, "1").aliases
    assert current_alias_version(client, name, CHAMPION) == "1"


@pytest.mark.integration
def test_moving_an_alias_archives_the_previous_version(
    two_versions: dict[str, Any],
) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    client = client_for(uri)

    promote(name, "1", tracking_uri=uri)
    assert client.get_model_version(name, "1").tags["archived"] == "false"

    promotion = promote(name, "2", tracking_uri=uri)

    assert isinstance(promotion, Promotion)
    assert promotion.previous_version == "1"
    assert promotion.version == "2"
    assert promotion.describe() == "champion: 1 -> 2"

    assert get_version_by_alias(name, CHAMPION, uri).version == "2"
    assert client.get_model_version(name, "1").tags["archived"] == "true"
    assert client.get_model_version(name, "2").tags["archived"] == "false"
    # Алиас переехал, а статус версии не изменился. В старом API стадия и была
    # этим состоянием, поэтому при алиасах нужен отдельный тег.
    assert client.get_model_version(name, "1").status == "READY"


@pytest.mark.integration
def test_promoting_an_older_version_back_is_a_normal_rollback(
    two_versions: dict[str, Any],
) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    client = client_for(uri)

    promote(name, "1", tracking_uri=uri)
    promote(name, "2", tracking_uri=uri)
    rollback = promote(name, "1", tracking_uri=uri)

    assert rollback.previous_version == "2"
    assert rollback.describe() == "champion: 2 -> 1"
    assert get_version_by_alias(name, CHAMPION, uri).version == "1"
    assert client.get_model_version(name, "1").tags["archived"] == "false"
    assert client.get_model_version(name, "2").tags["archived"] == "true"
    # Обе версии на месте: откат ничего не удаляет.
    assert [item.version for item in list_versions(name, uri)] == ["1", "2"]


@pytest.mark.integration
def test_first_promotion_reports_an_unset_previous_version(
    two_versions: dict[str, Any],
) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    assert current_alias_version(client_for(uri), name, CHALLENGER) is None

    promotion = promote(name, "2", alias=CHALLENGER, tracking_uri=uri)

    assert promotion.previous_version is None
    assert promotion.describe() == "challenger: <unset> -> 2"


@pytest.mark.unit
def test_loading_a_missing_alias_raises(two_versions: dict[str, Any]) -> None:
    """Отрицательный случай, на котором держится глава README про алиасы."""
    with pytest.raises(MlflowException, match="alias .* not found"):
        get_version_by_alias(two_versions["name"], "production", two_versions["uri"])


@pytest.mark.unit
def test_delete_alias_removes_the_pointer(two_versions: dict[str, Any]) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    client = client_for(uri)
    set_alias(client, name, CHALLENGER, "2")
    assert current_alias_version(client, name, CHALLENGER) == "2"

    delete_alias(client, name, CHALLENGER)

    assert current_alias_version(client, name, CHALLENGER) is None


@pytest.mark.integration
def test_require_alias_explains_the_failure(two_versions: dict[str, Any]) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    set_alias(client_for(uri), name, CHAMPION, "1")

    with pytest.raises(LookupError) as caught:
        require_alias(name, "production", uri)

    message = str(caught.value)
    assert "alias @production does not exist" in message
    assert "available aliases: @champion" in message
    assert "Registered model alias production not found" in message


@pytest.mark.integration
def test_require_version_lists_known_versions(two_versions: dict[str, Any]) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    assert require_version(name, "2", uri) == "2"

    with pytest.raises(LookupError, match="known versions: 1, 2"):
        require_version(name, "99", uri)


# Загрузка
# Все пути загрузки возвращают настоящий класс, а их предсказания — это
# предсказания артефакта, а не заново собранной модели.


@pytest.mark.integration
def test_load_by_version_matches_a_locally_built_model(
    two_versions: dict[str, Any], tiny_model: RegressionMLP
) -> None:
    loaded = load_by_version(two_versions["name"], 1, two_versions["uri"])

    assert isinstance(loaded, RegressionMLP)
    assert loaded.config.n_features == N_FEATURES
    assert predict_with_loaded(loaded, ROWS) == predict(tiny_model, ROWS)


@pytest.mark.integration
def test_load_by_alias_and_by_version_agree(two_versions: dict[str, Any]) -> None:
    uri, name = two_versions["uri"], two_versions["name"]
    promote(name, "1", tracking_uri=uri)

    by_version = load_by_version(name, 1, uri)
    by_alias = load_by_alias(name, CHAMPION, uri)

    assert predict_with_loaded(by_version, ROWS) == predict_with_loaded(by_alias, ROWS)
    assert by_alias.config.hidden_sizes == by_version.config.hidden_sizes == (4,)


@pytest.mark.integration
def test_loaded_model_keeps_its_config(two_versions: dict[str, Any]) -> None:
    """Pickle хранит весь объект, поэтому ``config`` переживает загрузку."""
    loaded = load_by_version(two_versions["name"], 2, two_versions["uri"])
    assert isinstance(loaded.config, ModelConfig)
    assert loaded.config.to_dict() == {"n_features": 3, "hidden_sizes": [4]}


@pytest.mark.integration
def test_predict_with_loaded_rejects_a_wrong_width(
    two_versions: dict[str, Any],
) -> None:
    """Проверка ширины живёт в ``mlops.model.predict`` и должна оставаться."""
    loaded = load_by_version(two_versions["name"], 1, two_versions["uri"])
    with pytest.raises(ValueError, match="expected 3 features"):
        predict_with_loaded(loaded, [[1.0, 2.0]])


# Командная строка
# Три подкоманды — это и есть описанный порядок работы, поэтому они
# проверяются через ``main``, а не только через вызываемые функции.


@pytest.mark.slow
@pytest.mark.integration
def test_cli_register_promote_and_predict_roundtrip(
    tracking_uri: str,
    experiment_id: str,
    saved_model_dir: Path,
    model_name: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_run(tracking_uri, experiment_id, model_name, 0.95, "4", saved_model_dir)

    assert (
        main(
            [
                "register",
                "--tracking-uri",
                tracking_uri,
                "--experiment",
                "registry-tests",
                "--run-name",
                model_name,
                "--model-name",
                model_name,
                "--set-alias",
                CHALLENGER,
            ]
        )
        == 0
    )
    registered = capsys.readouterr().out
    assert "registered version 1" in registered
    assert "test r2=0.950000" in registered
    assert f"alias: {CHALLENGER} -> 1" in registered

    assert (
        main(
            [
                "promote",
                "--tracking-uri",
                tracking_uri,
                "--model-name",
                model_name,
                "--version",
                "1",
                "--alias",
                CHAMPION,
            ]
        )
        == 0
    )
    assert f"{model_name}: champion: <unset> -> 1" in capsys.readouterr().out

    assert (
        main(
            [
                "predict",
                "--tracking-uri",
                tracking_uri,
                "--model-name",
                model_name,
                "--alias",
                CHAMPION,
                "--features",
                "1.0, 2.0,3",
            ]
        )
        == 0
    )
    predicted = capsys.readouterr().out
    assert f"source: models:/{model_name}@champion" in predicted
    assert "prediction:" in predicted

    assert (
        main(
            [
                "predict",
                "--tracking-uri",
                tracking_uri,
                "--model-name",
                model_name,
                "--version",
                "1",
                "--features",
                "1.0,2.0,3.0",
            ]
        )
        == 0
    )
    by_version = capsys.readouterr().out
    assert f"source: models:/{model_name}/1" in by_version
    # Алиас и номер версии должны указывать на один артефакт и дать одно число.
    assert by_version.split("prediction:")[1] == predicted.split("prediction:")[1]


@pytest.mark.slow
@pytest.mark.unit
def test_cli_predict_reports_a_missing_alias(
    tracking_uri: str,
    experiment_id: str,
    saved_model_dir: Path,
    model_name: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_id = make_run(
        tracking_uri, experiment_id, model_name, 0.8, "4", saved_model_dir
    )
    register_from_run(run_id, "model", model_name, "cli", tracking_uri=tracking_uri)

    with pytest.raises(SystemExit) as caught:
        main(
            [
                "predict",
                "--tracking-uri",
                tracking_uri,
                "--model-name",
                model_name,
                "--alias",
                "production",
                "--features",
                "1,2,3",
            ]
        )

    assert caught.value.code == 2
    assert "alias @production does not exist" in capsys.readouterr().err


@pytest.mark.unit
def test_parse_features_rejects_bad_input() -> None:
    assert parse_features("1, 2.5 ,-3") == [1.0, 2.5, -3.0]
    with pytest.raises(ValueError, match="not a number"):
        parse_features("1,x,3")
    with pytest.raises(ValueError, match="empty value"):
        parse_features("1,,3")
