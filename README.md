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
| 8 | [Docker](hw8/README.md) | Два образа: обучение и инференс без torch, волюмы, non-root, кэш слоёв | ☑ |
| 10 | [Kubernetes](hw10/README.md) | kind-кластер, Deployment и Service, самовосстановление, раскатка 0.1.1 и откат, namespaces | ☑ |

ДЗ9 (docker compose) пропущено по согласованию — поэтому в таблице нет строки 9.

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
│                               #           registry, export, exceptions,
│                               #           serve (ДЗ8), container_train (ДЗ8)
├── tests/                      # тесты ДЗ4—ДЗ8 (unit, integration, e2e)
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
│   ├── test_serve.py           # ДЗ8 — сервис инференса
│   ├── test_container_train.py # ДЗ8 — обучение внутри контейнера
│   └── test_e2e.py
├── docker/                     # ДЗ8 — образы
│   ├── Dockerfile.serve        #    сервис: без torch
│   ├── Dockerfile.train        #    обучение: multi-stage
│   ├── requirements-serve.txt
│   └── requirements-train.txt
├── .dockerignore               # ДЗ8 — что не попадает в контекст сборки
├── k8s/                        # ДЗ10 — манифесты кластера
│   ├── kind-config.yaml        #    1 control plane + 3 worker, node image, порт 30080
│   ├── namespace.yaml          #    stage и production
│   ├── pod.yaml                #    голый под — контрастный объект
│   ├── deployment.yaml         #    3 реплики, пробы, ConfigMap с моделью
│   └── service.yaml            #    NodePort 30080 и DNS-имя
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
├── hw7/README.md               # ДЗ7 — реестр моделей и ONNX
├── hw8/README.md               # ДЗ8 — Docker
└── hw10/README.md              # ДЗ10 — Kubernetes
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

## ДЗ8: Docker

```bash
docker build -f docker/Dockerfile.serve -t mlops-serve:0.1.0 .
docker build -f docker/Dockerfile.train -t mlops-train:0.1.0 .

docker run -d --name mlops-serve -p 8000:8000 -v "%CD%/data:/models:ro" mlops-serve:0.1.0

curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\": [[1.0, 2.0, 3.0]]}"
```

```text
REPOSITORY      TAG     IMAGE ID       CREATED          SIZE
mlops-train     0.1.0   5eb7fddeee92   2 minutes ago    2.7GB
mlops-serve     0.1.0   cfe10c27033    10 minutes ago   407MB
```

```text
> docker exec mlops-serve python -c "import torch"
ModuleNotFoundError: No module named 'torch'
```

```text
> curl -X POST http://127.0.0.1:8000/predict -d "{\"features\": [[1.0, 2.0, 3.0]]}"
{"predictions":[5.087316513061523],"n_rows":1}
```

Два образа вместо одного: `mlops-serve` в 6.6 раза меньше тренерского и
физически не содержит фреймворк обучения, поэтому `import torch` в нём падает.
Граф приезжает по `:ro`-монтированию в `/models`, так что один и тот же образ
обслуживает любую модель, продвинутую реестром; без монтирования сервис отвечает
`503` с текстом, называющим исправление, и продолжает работать. Артефакты
обучения уходят в том или в bind mount, процесс работает от `uid 1000`, а
холодная сборка (`604.8 s` / `130.8 s`) сокращается до `5 s` благодаря порядку
слоёв. Подробности — в [`hw8/README.md`](hw8/README.md).

## ДЗ10: Kubernetes

```bash
kind create cluster --config k8s/kind-config.yaml
kind load docker-image mlops-serve:0.1.0 --name mlops
kubectl create configmap mlops-model -n stage --from-file=model.onnx=data/model.onnx
kubectl apply -f k8s/ -n stage
kubectl get pods -n stage -o wide
curl -s http://localhost:30080/health
```

```text
$ kubectl get nodes
NAME                  STATUS   ROLES           AGE   VERSION
mlops-control-plane   Ready    control-plane   74s   v1.32.2
mlops-worker          Ready    <none>          59s   v1.32.2
mlops-worker2         Ready    <none>          59s   v1.32.2
mlops-worker3         Ready    <none>          59s   v1.32.2
```

```text
$ kubectl get deploy -n stage
NAME          READY   UP-TO-DATE   AVAILABLE   AGE
mlops-serve   3/3     1            3           2m14s
```

```text
$ curl -s -i http://localhost:30080/health
HTTP/1.1 200 OK
{"status":"ok","model_path":"/models/model.onnx","n_features":3,"opset":20,"providers":["CPUExecutionProvider"]}
```

Кластер — четыре контейнера `kindest/node:v1.32.2` (control plane и три
worker-а) на одном ядре WSL 2, то есть Kubernetes-in-Docker без единой
виртуальной машины на узел. Образ доставлен в узлы через `kind load`, потому
что реестра нет, а модель — ConfigMap-ом в 2 348 байт, смонтированным
`subPath`-ом файлом, чтобы путь `/models/model.onnx` совпадал с ДЗ8. Голый
под удаляется навсегда (`ownerReferences` пуст), а Deployment из трёх реплик
восстанавливает убитый под за 3 секунды, и его три пода разъехались по трём
worker-узлам. Раскатка на несуществующий тег дала `ImagePullBackOff`
при `READY 3/3` — `maxUnavailable: 0` не дал уронить здоровые поды; откат и
раскатка на `0.1.1` подтверждены `rollout history` (ревизии 1→4, причём
ревизия 1 израсходована первым откатом) и `MLOPS_APP_VERSION=0.1.1` внутри
пода. Второй namespace не принял тот же манифест: `NodePort` кластерный, а не
namespace-локальный. Подробности, включая ловушку с cgroup v1 и падение
`kubeadm` на `kindest/node:v1.37.0`, — в [`hw10/README.md`](hw10/README.md).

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

# ДЗ8 (Docker)
docker build -f docker/Dockerfile.serve -t mlops-serve:0.1.0 .
docker build -f docker/Dockerfile.train -t mlops-train:0.1.0 .
docker run -d --name mlops-serve -p 8000:8000 -v "%CD%/data:/models:ro" mlops-serve:0.1.0
docker exec mlops-serve python -c "import torch"
docker exec mlops-serve /bin/sh -c "touch /models/probe.txt; echo exit=$?"
docker volume create mlops-artifacts
docker run --rm -v mlops-artifacts:/app/data alpine ls -l /app/data
docker stop mlops-serve
docker start mlops-serve
docker restart mlops-serve
docker rm -f mlops-serve mlops-serve-novolume
docker builder prune -f
docker image prune -f

# ДЗ10 (Kubernetes)
kind create cluster --config k8s/kind-config.yaml
kubectl cluster-info --context kind-mlops
kubectl get nodes -o wide
docker ps --format "{{.Names}}\t{{.Image}}"
kubectl apply -f k8s/namespace.yaml
kubectl get namespaces
kind load docker-image mlops-serve:0.1.0 --name mlops
docker exec mlops-control-plane crictl images
kubectl create configmap mlops-model -n stage --from-file=model.onnx=data/model.onnx
kubectl apply -f k8s/ -n stage
kubectl get deploy,pods,svc,endpoints -n stage -o wide
curl -s -i http://localhost:30080/health
kubectl delete pod mlops-serve-6cbfd88864-s4ggs -n stage
kubectl scale deployment mlops-serve --replicas=5 -n stage
kubectl set image deployment/mlops-serve mlops-serve=mlops-serve:0.1.1 -n stage
kubectl rollout status deployment/mlops-serve -n stage --timeout=120s
kubectl rollout history deployment/mlops-serve -n stage
kubectl rollout undo deployment/mlops-serve -n stage
kubectl exec deploy/mlops-serve -n stage -- env
kubectl delete namespace stage production --timeout=120s
kind delete cluster --name mlops

# ДЗ1 (отдельный проект)
cd hw1
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```
