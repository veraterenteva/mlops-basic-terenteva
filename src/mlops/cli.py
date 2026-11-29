"""Командная строка для всех стадий пайплайна.

Каждая стадия DVC вызывает одну и ту же точку входа со своей подкомандой,
поэтому тесты проходят пайплайн так же, как пользователь.

``generate``, ``prepare``, ``train``, ``evaluate`` и ``all`` — это стадии DVC,
и MLflow им не нужен. ``track`` — надстройка: она прогоняет те же четыре
стадии и затем записывает результат в MLflow. MLflow импортируется лениво
внутри этой ветки, так что обычная стадия не платит за импорт и не требует
запущенного сервера.

``profile`` — диагностическая команда и стадией DVC не является: она пишет в
``profiling/``, который исключён из git, и иначе добавляла бы минуту
инструментирования к каждому ``dvc repro`` без пользы для модели.

``register``, ``promote`` и ``predict`` работают с реестром моделей и стадиями
DVC тоже не являются: они обращаются к уже существующему хранилищу, а модель,
которую они публикуют, обучена более ранней стадией. Все три импортируют
``mlops.registry`` внутри своей ветки, поэтому ``dvc repro`` по-прежнему не
импортирует mlflow.

``export`` — исключение, и только в локальной форме. ``export --from-file``
читает ``data/model.pt`` и является настоящей стадией DVC: ONNX-файл — это
производная от чекпоинта, и ``dvc repro`` должен пересобирать его без сети.
Форма ``export --alias``/``--version`` читает реестр и относится к релизу, а не
к пайплайну.

torch импортируют ``mlops.train``, ``mlops.evaluate`` и ``mlops.model``, и
стадии DVC вызывают их через этот модуль. Поэтому импорт отложен до функции,
которой он нужен: иначе ``onnx-predict`` тянул бы torch в память, хотя весь
смысл команды в том, чтобы работать без него.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mlops.config import DEFAULT_PARAMS, Paths, load_params
from mlops.data import DatasetStats, load_csv, load_stats, prepare_dataset
from mlops.generate import generate_dataset


def default_params_text() -> str:
    """Возвращает содержимое ``params.yaml`` для свежего клона."""
    return "\n".join(f"{key}: {value}" for key, value in DEFAULT_PARAMS.items()) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Создаёт разборщик аргументов."""
    parser = argparse.ArgumentParser(
        prog="mlops",
        description=(
            "Synthetic regression pipeline: generate, prepare, train, evaluate."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="pipeline working directory (default: current directory)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("generate", help="create the raw synthetic dataset")
    subparsers.add_parser("prepare", help="clean, split and scale the dataset")
    subparsers.add_parser("train", help="fit the PyTorch regressor")
    subparsers.add_parser("evaluate", help="score the model and write metrics")
    subparsers.add_parser("stats", help="print the dataset summary from stats.json")

    all_stages = subparsers.add_parser("all", help="run every stage in order")
    all_stages.add_argument(
        "--test-size",
        type=float,
        default=None,
        help="override test_size from params.yaml",
    )

    profile_cmd = subparsers.add_parser(
        "profile",
        help="profile a short training loop with torch.profiler (diagnostic)",
    )
    profile_cmd.add_argument(
        "--steps",
        type=int,
        default=20,
        help="number of profiled optimisation steps (default: 20)",
    )
    profile_cmd.add_argument(
        "--output-dir",
        type=Path,
        default=Path("profiling"),
        help="directory for the trace and the tables (default: profiling)",
    )
    profile_cmd.add_argument(
        "--check-nan",
        action="store_true",
        help="report parameters with NaN/Inf gradients after the last backward",
    )

    track = subparsers.add_parser(
        "track",
        help="run every stage and record the result in MLflow",
    )
    track.add_argument(
        "--tracking-uri",
        default=None,
        help=(
            "MLflow tracking store; default: $MLFLOW_TRACKING_URI or "
            "http://127.0.0.1:5000"
        ),
    )
    track.add_argument(
        "--experiment",
        default="synthetic-regression",
        help="MLflow experiment name (default: synthetic-regression)",
    )
    track.add_argument(
        "--run-name",
        default=None,
        help="human-readable run name shown in the MLflow UI",
    )
    track.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "override a train-only parameter for this run only, without "
            "editing params.yaml (repeatable, e.g. --override epochs=30)"
        ),
    )

    register = subparsers.add_parser(
        "register",
        help="register a finished run's model as a new registry version",
    )
    register.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow store; default: $MLFLOW_TRACKING_URI or http://127.0.0.1:5000",
    )
    register.add_argument(
        "--experiment",
        default="synthetic-regression",
        help="experiment to search for the run (default: synthetic-regression)",
    )
    register.add_argument(
        "--run-name",
        required=True,
        help="mlflow.runName of the run whose model should be published",
    )
    register.add_argument(
        "--model-name",
        default=None,
        help="registered model name (default: mlops.registry.REGISTERED_MODEL_NAME)",
    )
    register.add_argument(
        "--set-alias",
        default=None,
        metavar="ALIAS",
        help="also point ALIAS at the new version (e.g. challenger)",
    )

    promote = subparsers.add_parser(
        "promote",
        help="move an alias to a version and archive the previous holder",
    )
    promote.add_argument("--version", required=True, help="version to promote")
    promote.add_argument(
        "--alias",
        default="champion",
        help="alias that should point at --version (default: champion)",
    )
    promote.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow store; default: $MLFLOW_TRACKING_URI or http://127.0.0.1:5000",
    )
    promote.add_argument(
        "--model-name",
        default=None,
        help="registered model name (default: mlops.registry.REGISTERED_MODEL_NAME)",
    )

    predict = subparsers.add_parser(
        "predict",
        help="score one row with a model loaded through the registry",
    )
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--alias", help="load models:/<name>@<alias>")
    source.add_argument("--version", help="load models:/<name>/<version>")
    predict.add_argument(
        "--features",
        required=True,
        help="comma-separated feature row, e.g. 1.0,2.0,3.0",
    )
    predict.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow store; default: $MLFLOW_TRACKING_URI or http://127.0.0.1:5000",
    )
    predict.add_argument(
        "--model-name",
        default=None,
        help="registered model name (default: mlops.registry.REGISTERED_MODEL_NAME)",
    )

    export = subparsers.add_parser(
        "export",
        help="translate a model to ONNX and prove the translation is faithful",
    )
    export_source = export.add_mutually_exclusive_group(required=True)
    export_source.add_argument(
        "--from-file",
        type=Path,
        default=None,
        help=(
            "export data/model.pt directly (this is the DVC stage: no registry, "
            "no server, deterministic offline)"
        ),
    )
    export_source.add_argument("--alias", help="export models:/<name>@<alias>")
    export_source.add_argument("--version", help="export models:/<name>/<version>")
    export.add_argument(
        "--output",
        type=Path,
        default=None,
        help="destination .onnx file (default: <root>/data/model.onnx)",
    )
    export.add_argument(
        "--rows",
        type=int,
        default=20,
        help="test rows used for the parity check (default: 20)",
    )
    export.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow store; default: $MLFLOW_TRACKING_URI or http://127.0.0.1:5000",
    )
    export.add_argument(
        "--model-name",
        default=None,
        help="registered model name (default: mlops.registry.REGISTERED_MODEL_NAME)",
    )

    onnx_predict = subparsers.add_parser(
        "onnx-predict",
        help="score one row with onnxruntime, without importing torch",
    )
    onnx_predict.add_argument(
        "--model",
        type=Path,
        default=None,
        help="path to the .onnx file (default: <root>/data/model.onnx)",
    )
    onnx_predict.add_argument(
        "--features",
        required=True,
        help="comma-separated feature row, e.g. 1.0,2.0,3.0",
    )
    return parser


def run_generate(paths: Paths) -> Path:
    """Запускает стадию generate."""
    params = load_params(paths.params)
    return generate_dataset(params, paths.raw)


def run_prepare(paths: Paths) -> tuple[Path, Path, Path]:
    """Запускает стадию prepare."""
    params = load_params(paths.params)
    return prepare_dataset(
        raw_path=paths.raw,
        params_seed=params["seed"],
        test_size=params["test_size"],
        data_dir=paths.data_dir,
    )


def run_train(paths: Paths) -> dict:
    """Запускает стадию train и возвращает историю по эпохам.

    ``mlops.train`` импортирует torch, поэтому импорт стоит здесь, а не на
    уровне модуля; см. докстринг модуля.
    """
    from mlops.train import train_model

    params = load_params(paths.params)
    return train_model(paths.train, paths.model, params)


def run_evaluate(paths: Paths) -> dict[str, float]:
    """Запускает стадию evaluate."""
    from mlops.evaluate import evaluate_model

    return evaluate_model(paths.test, paths.model, paths.metrics)


def run_all(paths: Paths, test_size: float | None = None) -> dict[str, float]:
    """Прогоняет все стадии по порядку и возвращает итоговые метрики."""
    run_generate(paths)
    params = load_params(paths.params)
    if test_size is not None:
        if not 0.0 < test_size < 1.0:
            raise ValueError("test_size must be between 0 and 1")
        params = {**params, "test_size": test_size}
        paths.params.write_text(
            "\n".join(f"{key}: {value}" for key, value in params.items()) + "\n",
            encoding="utf-8",
        )
    run_prepare(paths)
    run_train(paths)
    return run_evaluate(paths)


def run_track(
    paths: Paths,
    tracking_uri: str,
    experiment: str,
    run_name: str | None = None,
    overrides: dict | None = None,
) -> dict:
    """Прогоняет четыре стадии и записывает весь прогон в MLflow.

    В отличие от ``all``, команде нужен доступный трекер: проверка идёт до
    обучения. Запуск, который минуту учился и только потом узнал, что писать
    некуда, хуже, чем сразу выданная команда для копирования.
    """
    from mlops.experiment import apply_overrides, run_experiment
    from mlops.tracking import ensure_tracking_server

    ensure_tracking_server(tracking_uri)
    run_generate(paths)
    run_prepare(paths)

    params = load_params(paths.params)
    if overrides:
        params = apply_overrides(params, overrides)

    try:
        return run_experiment(
            root=paths.root,
            params=params,
            tracking_uri=tracking_uri,
            experiment=experiment,
            run_name=run_name,
        )
    finally:
        _restore_pipeline_artefacts(paths)


def run_register(
    tracking_uri: str,
    experiment: str,
    run_name: str,
    model_name: str | None = None,
    set_alias: str | None = None,
) -> dict:
    """Публикует модель завершённого запуска как новую версию реестра.

    Описание собирается из самого запуска (параметры, метрики, теги git и DVC),
    а не из командной строки, поэтому текст в реестре не расходится с тем, что
    обучили. ``--set-alias`` необязателен намеренно: опубликовать кандидата и
    назначить его рабочим — разные решения, и второе заслуживает отдельной
    команды и отдельной записи в истории.
    """
    from mlops.registry import (
        REGISTERED_MODEL_NAME,
        build_description,
        client_for,
        find_run_by_name,
        register_from_run,
        run_facts,
    )
    from mlops.registry import set_alias as assign_alias

    name = model_name or REGISTERED_MODEL_NAME
    client = client_for(tracking_uri)
    run_id = find_run_by_name(client, experiment, run_name)
    facts = run_facts(client, run_id)
    source = f"runs:/{run_id}/model"
    description = build_description(
        version_source=source,
        params=facts["params"],
        metrics=facts["metrics"],
        tags=facts["tags"],
    )
    version = register_from_run(
        run_id=run_id,
        artifact_path="model",
        name=name,
        description=description,
        tags={
            "registered_from_experiment": experiment,
            "registered_from_run_name": run_name,
        },
        tracking_uri=tracking_uri,
    )
    if set_alias:
        assign_alias(client, name, set_alias, version.version)

    print(f"registered version {version.version} (run {run_id})")
    print(f"model: {name}")
    print(f"source: {source}")
    print("description:")
    for line in description.splitlines():
        print(f"  {line}")
    if set_alias:
        print(f"alias: {set_alias} -> {version.version}")
    return {
        "name": name,
        "version": version.version,
        "run_id": run_id,
        "description": description,
    }


def run_promote(
    version: str,
    alias: str = "champion",
    tracking_uri: str = "",
    model_name: str | None = None,
) -> dict:
    """Переносит ``alias`` на ``version`` и печатает, куда он указывал раньше."""
    from mlops.registry import REGISTERED_MODEL_NAME, promote

    name = model_name or REGISTERED_MODEL_NAME
    result = promote(
        name=name,
        version=version,
        alias=alias,
        tracking_uri=tracking_uri or None,
    )
    print(f"{name}: {result.describe()}")
    if result.previous_version and result.previous_version != result.version:
        print(f"archived version {result.previous_version} (archived=true)")
    print(f"version {result.version} is now @{result.alias} (archived=false)")
    return {
        "name": name,
        "alias": result.alias,
        "version": result.version,
        "previous_version": result.previous_version,
    }


def parse_features(raw: str) -> list[float]:
    """Превращает ``"1.0, 2.0,3"`` в ``[1.0, 2.0, 3.0]``."""
    values: list[float] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            raise ValueError(f"empty value in --features: {raw!r}")
        try:
            values.append(float(text))
        except ValueError as exc:
            raise ValueError(f"not a number in --features: {text!r}") from exc
    if not values:
        raise ValueError("--features must contain at least one value")
    return values


def run_predict(
    features: str,
    alias: str | None = None,
    version: str | None = None,
    tracking_uri: str = "",
    model_name: str | None = None,
) -> dict:
    """Загружает модель через реестр и считает одну строку.

    Ни номера запуска, ни пути к файлу здесь нет: на входе только имя модели
    и алиас или номер версии. Поэтому функция печатает, какой адрес она
    разрешила, а не только число.
    """
    from mlops.exceptions import require_alias, require_version
    from mlops.registry import (
        REGISTERED_MODEL_NAME,
        load_by_alias,
        load_by_version,
        predict_with_loaded,
    )

    name = model_name or REGISTERED_MODEL_NAME
    uri_tracking = tracking_uri or None
    row = parse_features(features)

    # Сначала проверяем алиас или версию: ``mlflow.pytorch.load_model`` тоже
    # падает на отсутствующем алиасе, но уже внутри своей подсистемы
    # артефактов, и человек видит длинный трейсбек вместо одной строки.
    try:
        if alias:
            require_alias(name, alias, uri_tracking)
            source = f"models:/{name}@{alias}"
        elif version:
            require_version(name, version, uri_tracking)
            source = f"models:/{name}/{version}"
        else:  # pragma: no cover - argparse enforces one of the two
            raise ValueError("either --alias or --version is required")
    except LookupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    model = (
        load_by_alias(name, alias, uri_tracking)
        if alias
        else load_by_version(name, version or "", uri_tracking)
    )

    prediction = predict_with_loaded(model, [row])
    hidden = list(model.config.hidden_sizes)
    print(f"source: {source}")
    print(f"config: n_features={model.config.n_features} hidden_sizes={hidden}")
    print(f"features: {row}")
    print(f"prediction: {prediction[0]:.6f}")
    return {
        "source": source,
        "features": row,
        "prediction": prediction[0],
        "hidden_sizes": hidden,
    }


def sample_feature_rows(path: Path, count: int, n_features: int) -> list[list[float]]:
    """Берёт ``count`` строк признаков из подготовленной выборки для паритета.

    ``data/test.csv`` лучше случайного шума тем, что эти строки прошли через
    тот же scaler, что и обучение: на значениях вне обучающего распределения
    проверка показала бы в основном одинаковое насыщение обоих рантаймов.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"test split not found: {path} (run `uv run dvc repro` first)"
        )
    dataset = load_csv(path)
    if dataset.n_features != n_features:
        raise ValueError(
            f"{path} has {dataset.n_features} features, the model expects {n_features}"
        )
    rows = [[float(value) for value in row] for row in dataset.features[:count]]
    if not rows:
        raise ValueError(f"{path} contains no rows")
    return rows


def _format_shape(info: Mapping[str, Any]) -> str:
    """Печатает сигнатуру входа или выхода как ``features: float32 (batch, 3)``."""
    dimensions = info["shape"]
    if not isinstance(dimensions, Sequence):
        raise TypeError(f"shape must be a sequence, got {type(dimensions).__name__}")
    shape = ", ".join(str(dimension) for dimension in dimensions)
    return f"{info['name']}: {info['dtype']} ({shape})"


def run_export(
    output: Path,
    test_path: Path,
    from_file: Path | None = None,
    alias: str | None = None,
    version: str | None = None,
    rows: int = 20,
    tracking_uri: str = "",
    model_name: str | None = None,
) -> dict:
    """Экспортирует модель в ONNX, проверяет граф и подтверждает паритет.

    Источников три, и они нужны для разного. ``--from-file`` читает
    ``data/model.pt`` и используется стадией DVC: без сервера и сети, побайтово
    воспроизводимо. ``--alias`` и ``--version`` читают реестр и показывают, что
    публикация версии в ONNX — отдельный шаг релиза.

    При расхождении паритета функция возвращает ``{"passed": False, ...}``, а
    не бросает исключение: вызывающему нужно напечатать весь отчёт, и
    расхождение — это результат, который стоит прочитать.
    """
    from mlops.export import (
        benchmark_onnx,
        export_onnx,
        parity_check,
        verify_onnx,
    )

    if from_file is not None:
        from mlops.model import load_model

        model = load_model(from_file)
        source = str(from_file)
    else:
        from mlops.exceptions import require_alias, require_version
        from mlops.registry import (
            REGISTERED_MODEL_NAME,
            load_by_alias,
            load_by_version,
        )

        name = model_name or REGISTERED_MODEL_NAME
        uri = tracking_uri or None
        if alias:
            require_alias(name, alias, uri)
            source = f"models:/{name}@{alias}"
            model = load_by_alias(name, alias, uri)
        elif version:
            require_version(name, version, uri)
            source = f"models:/{name}/{version}"
            model = load_by_version(name, version, uri)
        else:  # pragma: no cover - argparse enforces one source
            raise ValueError("either --from-file, --alias or --version is required")

    config = model.config
    export_onnx(model, config, output)
    report = verify_onnx(output, config)
    features = sample_feature_rows(test_path, rows, config.n_features)
    parity = parity_check(model, output, features)
    timing = benchmark_onnx(model, output, features)

    hidden = list(config.hidden_sizes)
    print(f"source: {source}")
    print(f"config: n_features={config.n_features} hidden_sizes={hidden}")
    opset_version = report["opset"]
    print(f"exported: {output} (opset {opset_version}, dynamic batch axis 'batch')")
    print(
        f"graph: nodes={report['nodes']} initializers={report['initializers']} "
        f"bytes={report['file_bytes']}"
    )
    print(f"  input : {_format_shape(report['inputs'][0])}")
    print(f"  output: {_format_shape(report['outputs'][0])}")
    verdict = "PASS" if parity["passed"] else "FAIL"
    max_abs_diff = parity["max_abs_diff"]
    mean_abs_diff = parity["mean_abs_diff"]
    print(
        f"parity over {parity['rows']} test rows: "
        f"max_abs_diff={max_abs_diff:.12g} "
        f"mean_abs_diff={mean_abs_diff:.12g} "
        f"atol={parity['atol']:g} {verdict}"
    )
    print("benchmark (same batch, 200 repeats, warm-up discarded):")
    print(f"  torch       : {timing['torch_ms']:.6f} ms/call")
    print(f"  onnxruntime : {timing['onnx_ms']:.6f} ms/call")
    print(
        f"  speedup     : {timing['speedup']:.3f}x "
        "(torch_ms / onnx_ms; below 1 means torch is faster)"
    )
    print(
        "note: the absolute numbers are sub-millisecond, so read the ratio with "
        "care. On CPU this ONNX graph usually wins because it removes five "
        "nn.Module dispatches per call, not because its kernels are better; a "
        "large model would be kernel-bound on both runtimes and the ratio would "
        "move toward 1. No GPU or CUDA provider is involved anywhere here. ONNX "
        "is shipped for framework independence first and latency second."
    )
    return {
        "source": source,
        "output": str(output),
        "config": config.to_dict(),
        "opset": report["opset"],
        "nodes": report["nodes"],
        "initializers": report["initializers"],
        "file_bytes": report["file_bytes"],
        "parity": parity,
        "benchmark": timing,
        "passed": parity["passed"],
    }


def run_onnx_predict(path: Path, features: str) -> dict:
    """Считает одну строку только через onnxruntime.

    Ни эта функция, ни вызываемый модуль не импортируют torch: ширина входа
    читается из самого графа, и это и есть доказательство, что артефакт не
    зависит от фреймворка обучения.
    """
    from mlops.export import INPUT_NAME, OUTPUT_NAME, onnx_predict, open_session

    row = parse_features(features)
    session = open_session(path)
    width = session.get_inputs()[0].shape[-1]
    prediction = onnx_predict(path, [row])

    print(f"source: {path} (onnxruntime, CPUExecutionProvider)")
    print(f"config: n_features={width} (read from the ONNX graph, not from torch)")
    print(f"features: {row}")
    print(f"prediction: {prediction[0]:.6f}")
    print(f"torch imported in this process: {'torch' in sys.modules}")
    return {
        "source": str(path),
        "features": row,
        "prediction": prediction[0],
        "n_features": width,
        "torch_imported": "torch" in sys.modules,
        "input": INPUT_NAME,
        "output": OUTPUT_NAME,
    }


def _restore_pipeline_artefacts(paths: Paths) -> None:
    """Переобучает модель по параметрам, которые лежат на диске.

    Переопределение действует только на учтённый запуск, а файлы в ``data/``
    общие с DVC. Модель на 30 эпох, оставленная после сравнения, разошлась бы
    с ``params.yaml``, и следующий ``dvc status`` показал бы лишнее изменение.
    """
    if not paths.train.exists():
        return
    run_train(paths)
    run_evaluate(paths)


def _format_value(value: object) -> str:
    """Печатает одно число для консольной таблицы."""
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def print_stats(stats: DatasetStats) -> None:
    """Печатает ``stats.json`` компактной выровненной таблицей.

    Первой строки хватает, чтобы отличить дымовой тест от настоящего запуска.
    Ниже в том же виде идёт разбивка по признакам: так вывод читается в узком
    терминале.
    """
    print(
        f"rows={_format_value(stats.get('n_rows'))} "
        f"features={_format_value(stats.get('n_features'))} "
        f"duplicates={_format_value(stats.get('n_duplicates'))} "
        f"missing={_format_value(stats.get('n_missing'))} "
        f"target_mean={_format_value(stats.get('target_mean'))} "
        f"target_std={_format_value(stats.get('target_std'))}"
    )

    per_feature = stats["per_feature"]
    if not per_feature:
        return

    header = f"{'feature':<10} {'mean':>12} {'std':>12} {'min':>12} {'max':>12}"
    print(header)
    print("-" * len(header))
    for column in per_feature:
        print(
            f"{column['name']:<10} "
            f"{_format_value(column['mean']):>12} "
            f"{_format_value(column['std']):>12} "
            f"{_format_value(column['min']):>12} "
            f"{_format_value(column['max']):>12}"
        )


def run_stats(paths: Paths) -> DatasetStats:
    """Читает и печатает ``data/stats.json``, записанный стадией prepare."""
    stats = load_stats(paths.stats)
    print_stats(stats)
    return stats


#: Plain-language explanation of ``torch.profiler.schedule``.
SCHEDULE_EXPLANATION = """\
profiler schedule: wait=2 warmup=2 active=6 repeat=1
  wait   = 2  steps are not recorded at all, the loop reaches its steady state
  warmup = 2  the profiler is running but its results are thrown away, because
              the first instrumented step pays a one-off setup cost
  active = 6  only these steps are exported; they are the numbers below
  repeat = 1  the wait/warmup/active cycle runs once, then profiling stops
  Profiling fewer than wait+warmup+active steps would leave the trace empty."""


def run_profile(
    paths: Paths,
    steps: int = 20,
    output_dir: Path | None = None,
    check_nan: bool = False,
    wait: int = 2,
    warmup: int = 2,
    active: int = 6,
    repeat: int = 1,
) -> dict:
    """Профилирует настоящий цикл обучения и пишет отчёты в ``profiling/``.

    Нужен готовый ``data/train.csv`` от стадии prepare. Он именно требуется, а
    не генерируется на месте: на данных, которых пайплайн не производил,
    профайлер измерил бы другую программу.
    """
    from mlops.profiling import (
        export_trace,
        profile_memory,
        profile_training_step,
        resolve_device,
        synchronize,
    )

    if not paths.train.exists():
        raise FileNotFoundError(
            f"train split not found: {paths.train} "
            "(run `uv run python -m mlops.cli prepare` first)"
        )

    params = load_params(paths.params)
    directory = Path("profiling") if output_dir is None else output_dir
    directory.mkdir(parents=True, exist_ok=True)
    device = resolve_device()
    synchronize(device)

    print(f"device: {device.type} (CUDA available: {torch_cuda_available()})")
    print(SCHEDULE_EXPLANATION)
    print()

    result = profile_training_step(
        paths.train,
        params,
        steps=steps,
        wait=wait,
        warmup=warmup,
        active=active,
        repeat=repeat,
        trace_dir=directory / "traces",
        device=device,
    )

    memory = profile_memory(paths.train, params, steps=max(3, min(steps, 10)))
    trace_path = export_trace(directory / "traces", directory / "trace.json")

    cpu_table = str(result["sorted_by_self_cpu"])
    memory_table = str(result["memory_table"])
    (directory / "cpu_table.txt").write_text(cpu_table, encoding="utf-8")
    (directory / "memory_table.txt").write_text(memory_table, encoding="utf-8")
    (directory / "gradient_norms.json").write_text(
        json.dumps(result["gradient_norms"], indent=2),
        encoding="utf-8",
    )

    print("top operators by self CPU time (self_cpu_time_total)")
    print(cpu_table)
    print()
    print("memory, per-operator (self_cpu_memory_usage)")
    print(memory_table)
    print()
    print("gradient norms after the last backward (L2 per parameter)")
    print(json.dumps(gradient_norms_of(result), indent=2))
    print()
    print(
        f"peak memory: {result['peak_memory_mb']:.2f} MB "
        f"({result['peak_memory_source']})"
    )
    print(f"memory profiler events: {memory['event_count']}")
    print(f"trace: {trace_path}")
    if check_nan:
        broken = result["non_finite_gradients"]
        if broken:
            print(f"non-finite gradients: {', '.join(broken)}")
        else:
            print("non-finite gradients: none (no NaN/Inf in any gradient)")

    return {
        "cpu_table": cpu_table,
        "memory_table": memory_table,
        "gradient_norms": result["gradient_norms"],
        "non_finite_gradients": result["non_finite_gradients"],
        "peak_memory_mb": result["peak_memory_mb"],
        "trace_path": trace_path,
    }


def gradient_norms_of(result: dict) -> dict[str, float]:
    """Достаёт нормы градиентов из результата замера обычными числами."""
    raw = result["gradient_norms"]
    return {str(name): float(value) for name, value in raw.items()}


def torch_cuda_available() -> bool:
    """Сообщает, доступна ли CUDA, не импортируя torch на уровне модуля."""
    import torch

    return torch.cuda.is_available()


def _print_history(history: dict) -> None:
    """Печатает короткую сводку обучения вместо строки на эпоху."""
    epochs = history.get("epochs", [])
    final = history.get("final", {})
    if not epochs:
        print("train: no epochs recorded")
        return
    first = epochs[0]
    print(
        f"train: {len(epochs)} epochs, {first['train_loss']:.6f} -> "
        f"{final['train_loss']:.6f} train_loss, "
        f"val_r2 {final['r2']:.6f}"
    )


def main(argv: list[str] | None = None) -> int:
    """Точка входа для ``python -m mlops.cli``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = Paths(root=args.root)

    match args.command:
        case "generate":
            run_generate(paths)
        case "prepare":
            run_prepare(paths)
        case "train":
            _print_history(run_train(paths))
        case "evaluate":
            metrics = run_evaluate(paths)
            for name, value in metrics.items():
                print(f"{name}: {value:.6f}")
        case "stats":
            run_stats(paths)
        case "profile":
            run_profile(
                paths,
                steps=args.steps,
                output_dir=args.output_dir,
                check_nan=args.check_nan,
            )
        case "all":
            metrics = run_all(paths, test_size=args.test_size)
            for name, value in metrics.items():
                print(f"{name}: {value:.6f}")
        case "register":
            from mlops.tracking import resolve_tracking_uri

            run_register(
                tracking_uri=resolve_tracking_uri(args.tracking_uri),
                experiment=args.experiment,
                run_name=args.run_name,
                model_name=args.model_name,
                set_alias=args.set_alias,
            )
        case "promote":
            from mlops.tracking import resolve_tracking_uri

            run_promote(
                version=args.version,
                alias=args.alias,
                tracking_uri=resolve_tracking_uri(args.tracking_uri),
                model_name=args.model_name,
            )
        case "predict":
            from mlops.tracking import resolve_tracking_uri

            run_predict(
                features=args.features,
                alias=args.alias,
                version=args.version,
                tracking_uri=resolve_tracking_uri(args.tracking_uri),
                model_name=args.model_name,
            )
        case "export":
            tracking_uri = ""
            if args.alias or args.version:
                from mlops.tracking import resolve_tracking_uri

                tracking_uri = resolve_tracking_uri(args.tracking_uri)
            result = run_export(
                output=args.output or paths.onnx,
                test_path=paths.test,
                from_file=args.from_file,
                alias=args.alias,
                version=args.version,
                rows=args.rows,
                tracking_uri=tracking_uri,
                model_name=args.model_name,
            )
            if not result["passed"]:
                print(
                    "error: ONNX predictions diverge from the PyTorch model "
                    f"(max_abs_diff {result['parity']['max_abs_diff']:.6g} > "
                    f"atol {result['parity']['atol']:g})",
                    file=sys.stderr,
                )
                return 1
        case "onnx-predict":
            run_onnx_predict(args.model or paths.onnx, args.features)
        case "track":
            from mlops.experiment import parse_overrides
            from mlops.tracking import resolve_tracking_uri

            tracking_uri = resolve_tracking_uri(args.tracking_uri)
            overrides = parse_overrides(args.override)
            result = run_track(
                paths,
                tracking_uri=tracking_uri,
                experiment=args.experiment,
                run_name=args.run_name,
                overrides=overrides,
            )
            for name, value in result["metrics"].items():
                print(f"{name}: {value:.6f}")
            run = result["run"]
            print(f"mlflow run id: {run.run_id}")
            print(f"mlflow run url: {run.url}")
        case _:  # pragma: no cover - argparse rejects unknown commands first
            parser.error(f"unknown command: {args.command}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
