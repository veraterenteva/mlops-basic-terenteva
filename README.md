# mlops-basic-terenteva

### Студентка — Терентьева Вера Васильевна

Домашние задания по дисциплине **MLOps**.

## Домашние задания

| № | Задание | Описание | Документация | Готово |
| --- | --- | --- | --- | --- |
| 1 | Python Project Setup | Инициализация проекта с `uv`, Ruff и ty, тесты на pytest | [`hw1/README.md`](hw1/README.md) | ☑ |
| 2 | Git Branching | Ветки и Pull Request по Gitflow | [`hw2/README.md`](hw2/README.md) | ☑ |
| 3 | DVC | Установка DVC, remote, пайплайн и данные | [`hw3/README.md`](hw3/README.md) | ☑ |
| 4 | Testing | Тесты пайплайна от юнит до e2e, покрытие в pytest | [`hw4/README.md`](hw4/README.md) | ☑ |
| 5 | Experiment Tracking | MLflow: сервер, четыре рана, сравнение моделей | [`hw5/README.md`](hw5/README.md) | ☑ |
| 6 | DVC-эксперименты и профилирование | Очередь экспериментов DVC, графики, torch.profiler, профиль памяти, нормы градиентов | [`hw6/README.md`](hw6/README.md) | ☑ |
| 7 | [Model Registry и ONNX](hw7/README.md) | Версии и алиасы champion/challenger, откат, экспорт в ONNX с проверкой паритета | ☑ |

## Структура репозитория

```text
.
├── README.md
├── pyproject.toml              # корневой uv-проект (ДЗ3—ДЗ6)
├── uv.lock
├── .python-version
├── params.yaml                 # параметры пайплайна (DVC и MLflow)
├── dvc.yaml                    # описание стадий
├── dvc.lock
├── .dvc/                       # кэш и конфигурация DVC
├── src/
│   └── mlops/                  # пайплайн: config, data, model, metrics,
│                               #           generate, train, evaluate, cli,
│                               #           tracking, experiment,
│                               #           provenance, profiling, diagnostics,
│                               #           debug, benchmark,
│                               #           registry, export, exceptions
├── tests/                      # тесты ДЗ4—ДЗ7 (unit, integration, e2e)
│   ├── conftest.py
│   ├── test_metrics.py
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_config.py
│   ├── test_generate.py
│   ├── test_stages.py
│   ├── test_tracking.py
│   ├── test_profiling.py
│   ├── test_profiling_ext.py
│   ├── test_registry.py
│   ├── test_export.py
│   └── test_e2e.py
├── data/                       # артефакты пайплайна (под DVC)
├── hw1/                        # ДЗ1 — отдельный uv-проект
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── src/mlops_hw1/
│   └── tests/test_stats.py
├── hw2/README.md               # ДЗ2 — описание веток и PR
├── hw3/README.md               # ДЗ3 — DVC
├── hw4/README.md               # ДЗ4 — тесты
├── hw5/README.md               # ДЗ5 — трекинг экспериментов
├── hw6/README.md               # ДЗ6 — DVC-эксперименты и профилирование
└── hw7/README.md               # ДЗ7 — реестр моделей и ONNX
```

## Два uv-проекта: что и откуда запускать

В репозитории два независимых uv-проекта. Они не конфликтуют: `uv` всегда
использует **ближайший** `pyproject.toml` вверх по дереву.

| Где запускать | Какой проект | Что запускается |
| --- | --- | --- |
| `cd hw1` | `hw1/pyproject.toml`, `hw1/uv.lock`, `hw1/.venv` | ДЗ1: `uv sync`, `uv run pytest`, `uv run python -m mlops_hw1`, `uv run ruff check .`, `uv run ty check` |
| корень | корневой `pyproject.toml`, `uv.lock`, `.venv` | ДЗ3—ДЗ7: `uv sync`, `uv run dvc repro`, `uv run pytest`, `uv run mlflow server`, `uv run python -m mlops.cli track`, `uv run python -m mlops.cli promote`, `uv run python -m mlops.cli export --alias champion`, `uv run python -m mlops.cli onnx-predict`, `uv run dvc exp run --run-all`, `uv run python -m mlops.cli profile`, `uv run ruff check .`, `uv run ty check` |

Корневой `pytest` собирает только `tests/` (`testpaths = ["tests"]`), поэтому
тесты ДЗ1 из корня не запускаются.

## ДЗ1: быстрый старт

```bash
cd hw1
uv sync
uv run python -m mlops_hw1
uv run pytest
```

Подробности — в [`hw1/README.md`](hw1/README.md).

## ДЗ2: что сделано с ветками

Подробное описание с SHA коммитов и списком открытых PR —
в [`hw2/README.md`](hw2/README.md). Кратко:

| Ветка | SHA | Коммит |
| --- | --- | --- |
| `main` | `81e9846` | оставлен один uv-проект в hw1 |
| `develop` | `0ddc16b` | docs: link created pull requests |
| `feature/add-rms` | `f56886e` | feat: add rms function |
| `feature/add-mode` | `5247218` | feat: add mode function |
| `release/0.2.0` | `5920942` | Merge branch 'develop' into release/0.2.0 |
| `hotfix/0.2.1` | `4c977e1` | fix: handle empty input |

Открыты Pull Request'ы
[#1](https://github.com/veraterenteva/mlops-basic-terenteva/pull/1),
[#2](https://github.com/veraterenteva/mlops-basic-terenteva/pull/2),
[#3](https://github.com/veraterenteva/mlops-basic-terenteva/pull/3),
[#4](https://github.com/veraterenteva/mlops-basic-terenteva/pull/4).

## ДЗ3: пайплайн и DVC

```bash
uv sync
uv run dvc repro
```

Стадии: `generate → prepare → train → evaluate`. Результат прогона:

```text
mse: 0.297656
rmse: 0.545579
mae: 0.428315
r2: 0.994599
```

Данные версионируются через DVC, remote — локальная папка вне репозитория.
Подробности — в [`hw3/README.md`](hw3/README.md).

## ДЗ4: тесты и покрытие

```bash
uv run pytest
```

```text
105 passed
TOTAL  440 stmts  5 miss  99%
Required test coverage of 85% reached. Total coverage: 98.86%
```

Тесты трёх уровней — `unit`, `integration`, `e2e`; используются фикстуры,
параметризация, `pytest.raises`, `pytest.approx`, `tmp_path` и фабрика фикстур.
Подробности — в [`hw4/README.md`](hw4/README.md).

## ДЗ5: трекинг экспериментов

```bash
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
uv run python -m mlops.cli track --tracking-uri http://127.0.0.1:5000 --run-name baseline-defaults
```

```text
r2: 0.991880
mlflow run id: adb301d7edfb494db893fc41b61b32e9
```

Модель переведена на PyTorch MLP. Трекинг добавлен отдельным слоем поверх
DVC-пайплайна, поэтому `dvc repro` работает и без сервера. Записаны четыре рана
(базовый, широкая сеть, большой шаг обучения, недообученная сеть), сравнение
и разбор — в [`hw5/README.md`](hw5/README.md).

## ДЗ6: DVC-эксперименты и профилирование

```bash
uv run dvc exp run --run-all --jobs 2
uv run dvc plots show
uv run python -m mlops.cli profile --steps 20 --output-dir profiling --check-nan
```

```text
146 passed
TOTAL  1235 stmts  70 miss  94%
Required test coverage of 85% reached. Total coverage: 94.33%
```

Пайплайн обогащён версионируемыми артефактами (`stats.json`, `dataset.json`,
`predictions.csv`, `history.csv`), шесть экспериментов поставлены в очередь
DVC и сравнены таблицей, обучение профилировано `torch.profiler` по времени
и памяти, нормы градиентов считаются и проверяются на `NaN`. В свипе
победила базовая конфигурация `[16, 16]` с шагом 0.05: ни один вариант её не
обошёл. Подробности — в [`hw6/README.md`](hw6/README.md).

## ДЗ7: реестр моделей и ONNX

```bash
uv run python -m mlops.cli register --run-name deep-net-hw7 --set-alias challenger
uv run python -m mlops.cli promote --version 3 --alias champion
uv run python -m mlops.cli export --alias champion --output data/model.onnx
```

```text
aliases: {'challenger': '3', 'champion': '3'}
parity over 20 test rows: max_abs_diff=9.53674316406e-07 mean_abs_diff=4.03076410294e-07 atol=1e-05 PASS
torch imported in this process: False
```

В реестре `synthetic-regression-mlp` три версии, чемпионом стала третья
(`[32, 32]`, `test_r2=0.992422` против `0.991880` у первой). Алиас двигается
одной командой в обе стороны, поэтому откат на версию 1 — та же одна команда.
Модель публикуется в ONNX с проверкой паритета: максимум расхождения с
PyTorch — `9.5e-07` при допуске `1e-05`, а `onnx-predict` считает ту же строку
без импорта torch. Подробности — в [`hw7/README.md`](hw7/README.md).

## Полная проверка репозитория

```bash
# ДЗ3—ДЗ7
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run dvc repro
uv run python -m mlops.cli track --help
uv run python -m mlops.cli stats
uv run python -m mlops.cli register --help
uv run python -m mlops.cli promote --help
uv run python -m mlops.cli onnx-predict --help
uv run python -m mlops.cli profile --help
uv run python -m mlops.debug
uv run python -m mlops.benchmark --steps 40
uv run dvc exp list -A

# ДЗ1 (отдельный проект)
cd hw1
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```
