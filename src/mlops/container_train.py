"""Входная точка обучения внутри контейнера: без uv, без dvc, без dev-инструментов.

``dvc.yaml`` вызывает ``uv run python -m mlops.cli <stage>``. На машине
разработчика это правильная команда, а в образе — нет: ни uv, ни dvc внутри нет,
потому что оркестрация прошла снаружи, до запуска контейнера. Поэтому модуль
вызывает те же стадии пайплайна в том же порядке и пишет те же файлы.

Кэша и проверки устаревания здесь нет: воспроизводимость дают ``params.yaml``,
скопированный в образ, и фиксированные seed'ы. MLflow подключается только при
заданном ``MLFLOW_TRACKING_URI``, иначе прогон идёт офлайн.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mlops.config import Params, Paths, load_params
from mlops.data import load_csv, prepare_dataset
from mlops.generate import generate_dataset

#: Сколько строк теста сравнивается между torch и onnxruntime после экспорта.
PARITY_ROWS = 20

#: Алиас, на который продвигает ``docker run -e MLFLOW_TRACKING_URI=...``.
PROMOTION_ALIAS = "champion"


def _elapsed(start: float) -> float:
    """Секунды с момента ``start`` с точностью до миллисекунд."""
    return round(time.perf_counter() - start, 3)


def _sample_rows(path: Path, count: int) -> list[list[float]]:
    """Взять первые ``count`` строк признаков из подготовленного теста.

    Строки прошли ту же стандартизацию, что и обучение, поэтому паритет
    сравнивается в том распределении, в котором модель работает.
    """
    dataset = load_csv(path)
    return [[float(value) for value in row] for row in dataset.features[:count]]


def _directory_size(path: Path) -> int:
    """Суммарный размер файлов, лежащих прямо в ``path``."""
    return sum(item.stat().st_size for item in path.glob("*") if item.is_file())


def run_pipeline(
    root: Path,
    output_dir: Path | None = None,
    epochs: int | None = None,
    track: bool = True,
    experiment: str = "synthetic-regression",
    run_name: str | None = None,
) -> dict[str, Any]:
    """Прогнать generate -> prepare -> train -> evaluate -> export и вернуть отчёт.

    ``epochs`` нужен для быстрых прогонов: он меняет только текущий запуск и
    никогда не перезаписывает ``params.yaml``, поэтому короткий прогон в
    контейнере не оставит на bind mount другой файл параметров.
    """
    root = Path(root).resolve()
    paths = Paths(root=root)
    data_dir = Path(output_dir).resolve() if output_dir else paths.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    # ``Paths`` выводит все артефакты из ``root/data``, но контейнеру могут дать
    # другой каталог (том или bind mount), поэтому пути строятся от ``data_dir``.
    raw = data_dir / "raw.csv"
    train_csv = data_dir / "train.csv"
    test_csv = data_dir / "test.csv"
    model_pt = data_dir / "model.pt"
    metrics_json = data_dir / "metrics.json"
    onnx_path = data_dir / "model.onnx"

    loaded = load_params(paths.params)
    if epochs is not None and epochs < 1:
        raise ValueError(f"epochs must be positive, got {epochs}")
    # Тип объявлен явно: без этого условная сборка ниже расширила бы его до
    # ``dict[str, object]`` и вызовы стадий перестали бы проверяться.
    params: Params = loaded if epochs is None else {**loaded, "epochs": epochs}

    timings: dict[str, float] = {}

    start = time.perf_counter()
    generate_dataset(params, raw)
    timings["generate"] = _elapsed(start)

    start = time.perf_counter()
    prepare_dataset(
        raw_path=raw,
        params_seed=params["seed"],
        test_size=params["test_size"],
        data_dir=data_dir,
    )
    timings["prepare"] = _elapsed(start)

    # Импорт torch отложен: проверка аргументов и ``--help`` остаются мгновенными,
    # а стоимость импорта попадает в ту стадию, которая её и платит.
    from mlops.train import train_model

    start = time.perf_counter()
    history = train_model(train_csv, model_pt, params)
    timings["train"] = _elapsed(start)

    from mlops.evaluate import evaluate_model

    start = time.perf_counter()
    metrics = evaluate_model(test_csv, model_pt, metrics_json)
    timings["evaluate"] = _elapsed(start)

    from mlops.export import export_onnx, parity_check, verify_onnx
    from mlops.model import load_model

    start = time.perf_counter()
    model = load_model(model_pt)
    export_onnx(model, model.config, onnx_path)
    report = verify_onnx(onnx_path, model.config)
    parity = parity_check(model, onnx_path, _sample_rows(test_csv, PARITY_ROWS))
    timings["export"] = _elapsed(start)

    if not metrics:  # pragma: no cover - a broken evaluate stage
        raise RuntimeError("evaluation produced no metrics")

    tracking_result = None
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if track and tracking_uri:
        tracking_result = log_to_mlflow(
            root=root,
            params=params,
            history=history,
            metrics=metrics,
            parity=parity,
            data_dir=data_dir,
            tracking_uri=tracking_uri,
            experiment=experiment,
            run_name=run_name,
        )

    return {
        "root": str(root),
        "data_dir": str(data_dir),
        "params": params,
        "timings": timings,
        "history": history,
        "metrics": metrics,
        "opset": report["opset"],
        "n_features": model.config.n_features,
        "file_bytes": report["file_bytes"],
        "parity": parity,
        "onnx": str(onnx_path),
        "artefacts_bytes": _directory_size(data_dir),
        "tracking": tracking_result,
    }


def log_to_mlflow(
    root: Path,
    params: Mapping[str, Any],
    history: Mapping[str, Any],
    metrics: Mapping[str, float],
    parity: Mapping[str, Any],
    data_dir: Path,
    tracking_uri: str,
    experiment: str,
    run_name: str | None,
) -> dict[str, Any]:
    """Залогировать прогон, зарегистрировать модель и продвинуть в ``@champion``.

    Всё, что связано с MLflow, импортируется здесь, чтобы офлайн-путь не платил за
    него. Ошибка возвращается, а не выбрасывается: артефакты на томе уже готовы, и
    терять результат обучения из-за сбоя сервера трекинга неправильно.
    """
    from mlops import tracking
    from mlops.experiment import model_summary
    from mlops.model import load_model
    from mlops.registry import (
        REGISTERED_MODEL_NAME,
        client_for,
        register_from_run,
        set_alias,
    )

    started = time.perf_counter()
    context = tracking.start_run(
        experiment=experiment,
        tracking_uri=tracking_uri,
        run_name=run_name,
        tags={"mlops.entrypoint": "container_train"},
    )
    try:
        tracking.log_params_dict(dict(params))
        # ``mlops.tracking`` принимает обычный ``dict``; явная копия дешевле, чем
        # расширять публичные сигнатуры того модуля ради одного вызова.
        tracking.log_history(dict(history))
        tracking.log_test_metrics(dict(metrics))

        model = load_model(data_dir / "model.pt")
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        tracking.log_model_config(model.config, parameter_count)
        tracking.log_torch_model(model, model.config.n_features)
        summary = model_summary(data_dir / "model.pt")
        tracking.log_text_artifact("model-summary.txt", summary)
        tracking.log_artifacts(
            [
                data_dir / "model.onnx",
                data_dir / "history.csv",
                data_dir / "metrics.json",
                data_dir / "predictions.csv",
            ]
        )

        description = (
            f"trained in a container from {root}/params.yaml; "
            f"epochs={params['epochs']} "
            f"hidden_sizes={params['hidden_sizes']} "
            f"onnx_parity_max_abs_diff={parity['max_abs_diff']:.6g}"
        )
        version = register_from_run(
            run_id=context.run_id,
            artifact_path="model",
            name=REGISTERED_MODEL_NAME,
            description=description,
            tags={"registered_from": "container_train"},
            tracking_uri=tracking_uri,
        )
        set_alias(
            client_for(tracking_uri),
            REGISTERED_MODEL_NAME,
            PROMOTION_ALIAS,
            version.version,
        )
    finally:
        tracking.end_run()

    return {
        "tracking_uri": tracking_uri,
        "experiment": experiment,
        "run_id": context.run_id,
        "run_url": context.url,
        "model_name": REGISTERED_MODEL_NAME,
        "version": version.version,
        "alias": PROMOTION_ALIAS,
        "seconds": _elapsed(started),
    }


def print_summary(report: dict[str, Any]) -> None:
    """Напечатать сводку, которую читают в ``docker logs``."""
    history = report["history"]
    final = history.get("final", {})
    epochs = len(history.get("epochs", []))
    parity = report["parity"]
    metrics = report["metrics"]

    print("=" * 72)
    print("container training summary")
    print("=" * 72)
    print(f"root        : {report['root']}")
    print(f"data dir    : {report['data_dir']}")
    epochs_requested = report["params"]["epochs"]
    hidden = report["params"]["hidden_sizes"]
    print(
        f"params      : n_features={report['n_features']} epochs={epochs_requested} "
        f"hidden_sizes={hidden} seed={report['params']['seed']}"
    )
    for stage in ("generate", "prepare", "train", "evaluate", "export"):
        print(f"  {stage:<9}: {report['timings'][stage]:>8.3f} s")
    train_loss = final.get("train_loss", 0.0)
    val_loss = final.get("val_loss", 0.0)
    r2 = final.get("r2", 0.0)
    print(
        f"training    : {epochs} epochs, final train_loss={train_loss:.6f} "
        f"val_loss={val_loss:.6f} r2={r2:.6f}"
    )
    print(
        "test metrics: "
        + " ".join(f"{name}={value:.6f}" for name, value in metrics.items())
    )
    print(
        f"onnx        : opset={report['opset']} n_features={report['n_features']} "
        f"bytes={report['file_bytes']}"
    )
    verdict = "PASS" if parity["passed"] else "FAIL"
    print(
        f"parity      : rows={parity['rows']} "
        f"max_abs_diff={parity['max_abs_diff']:.3g} "
        f"atol={parity['atol']:g} {verdict}"
    )
    print(f"artefacts   : {report['artefacts_bytes']} bytes in {report['data_dir']}")

    tracking_report = report.get("tracking")
    if tracking_report:
        print(
            f"mlflow      : run {tracking_report['run_id']} "
            f"({tracking_report['experiment']}), "
            f"{tracking_report['model_name']} v{tracking_report['version']} "
            f"-> @{tracking_report['alias']}"
        )
        print(f"mlflow url  : {tracking_report['run_url']}")
    else:
        print("mlflow      : skipped (MLFLOW_TRACKING_URI is not set)")
    print("=" * 72)


def build_parser() -> argparse.ArgumentParser:
    """Собрать разбор аргументов для точки входа контейнера."""
    parser = argparse.ArgumentParser(
        prog="python -m mlops.container_train",
        description=(
            "Run the DVC pipeline inside a container: no uv, no dvc, "
            "artefacts written to --output-dir."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="directory containing params.yaml (default: current directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="where artefacts go (default: <root>/data)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="override the epoch count for this run only (smoke tests)",
    )
    parser.add_argument(
        "--no-track",
        action="store_true",
        help="never log to MLflow, even when MLFLOW_TRACKING_URI is set",
    )
    parser.add_argument(
        "--experiment",
        default="synthetic-regression",
        help="MLflow experiment name (default: synthetic-regression)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="MLflow run name; default is generated by MLflow",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the report as JSON instead of the human summary",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа для ``python -m mlops.container_train``."""
    args = build_parser().parse_args(argv)
    report = run_pipeline(
        root=args.root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        track=not args.no_track,
        experiment=args.experiment,
        run_name=args.run_name,
    )
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print_summary(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
