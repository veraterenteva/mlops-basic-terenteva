# mlops-basic-terenteva

### Студентка — Терентьева Вера Васильевна

Репозиторий домашних работ по дисциплине MLOps: от настройки окружения до
сервиса в кластере Kubernetes. Ветки работ связаны в цепочку.

## Как устроен репозиторий

Работы идут цепочкой: `hw5-mlflow` ответвлена от `main`, `hw6-profiling` от
`hw5-mlflow`, следующая от неё, и так до `hw12-ci`. Ветка наследует всё
сделанное раньше, поэтому работа начинается с уже собранного проекта и
добавляет один слой: данные в DVC, трекинг запусков, реестр, образ, кластер,
настройки развёртывания, проверки на каждый коммит.

`main` содержит начало проекта: код пайплайна в первом варианте и отчёты
ДЗ1–ДЗ4, а полного набора файлов на нём нет.

| Ветка | Что добавляет | Отчёты в ветке | Коммитов сверх предыдущей |
| --- | --- | --- | --- |
| `main` | Каркас: uv-окружение, линтеры, тесты, ветвление по Gitflow, данные и стадии DVC | `hw1`, `hw2`, `hw3`, `hw4` | 0, начало цепочки |
| `hw5-mlflow` | Трекинг: параметры, метрики по эпохам, теги о версии кода и данных | `hw1`–`hw5` | 1 |
| `hw6-profiling` | Очередь экспериментов DVC и профилирование: время, память, нормы градиентов | `hw1`–`hw6` | 1 |
| `hw7-registry-onnx` | Реестр моделей с версиями и алиасами, экспорт в ONNX и проверка паритета | `hw1`–`hw7` | 1 |
| `hw8-docker` | Два образа: тренерский с torch и сервисный без него, модель подключается томом | `hw1`–`hw8` | 1 |
| `hw10-kubernetes` | Кластер kind, под, Deployment, Service, раскатка и откат без простоя | `hw1`–`hw8`, `hw10` | 2 |
| `hw11-kubernetes-config` | ConfigMap, Secret, PVC, лимиты и квота; у сервиса появляется ключ доступа | `hw1`–`hw8`, `hw10`, `hw11` | 5 |
| `hw12-ci` | GitHub Actions: линтер, четыре группы тестов, матрица, пайплайн DVC и артефакты | `hw1`–`hw8`, `hw10`–`hw12` | 6 |

Всего сверх `main` четырнадцать коммитов. Отдельной ветки для девятой работы
нет: она посвящена docker compose, её содержание вошло в ДЗ8 и ДЗ11, поэтому
отчёта нет. Ветки `develop` и `hotfix/0.2.1` сделаны на ДЗ2 как пример Gitflow.

## О чём проект

Модель предсказывает одно число по трём входным признакам. Это регрессия:
ответом служит величина, которую сравнивают с настоящей и считают ошибку,
поэтому метрики это mse, rmse, mae и r2, а accuracy требует готовых классов,
которых в такой задаче нет.

Данные синтетические, и целевое значение считается по известной формуле
`y = 2.5·f0 − 1.5·f1 + 0.75·f2 + шум`. Когда закон известен, проверяется не
только правдоподобность ответа, но и то, что модель выучила заложенное
правило. На реальных данных правильного правила никто не знает, и по одной
метрике непонятно, ошиблась модель или в таблице мало сигнала.

Проект собран слоями, и каждый слой появился потому, что предыдущего не
хватало. Git хранит код, а таблицы лежат отдельно: они меняются и весят
больше кода. DVC хранит данные по хешам и описывает пайплайн пятью
стадиями: `generate`, `prepare`, `train`, `evaluate` и `export`. MLflow
хранит запуски, реестр над ним даёт модели имя и номер версии, ONNX
позволяет сервису работать без PyTorch, поэтому образ в шесть раз меньше.
Docker даёт одинаковое окружение, Kubernetes держит копии, а ConfigMap,
Secret и PVC отделяют настройки, секреты и данные от образа.

Одиннадцатая работа переносит модель из ConfigMap в том и отделяет настройки
и секрет от образа. Двенадцатая замыкает цепочку проверок: те же команды
запускаются на каждый коммит и на каждый pull request, а результат виден в
одном списке задач.

## Домашние работы

| № | Тема | Что даёт проекту | Отчёт | Ветка |
| --- | --- | --- | --- | --- |
| 1 | Настройка проекта | Отдельный uv-проект в каталоге `hw1/` с линтером и тестами | [`hw1/README.md`](hw1/README.md) | `main` |
| 2 | Ветвление в Git | Ветки и Pull Request по Gitflow, поэтому правки идут в главную ветку через ревью | [`hw2/README.md`](hw2/README.md) | `main` |
| 3 | DVC | Данные и артефакты по хешам, пайплайн стадиями с явными входами и выходами | [`hw3/README.md`](hw3/README.md) | `main` |
| 4 | Тестирование | Три уровня тестов от одной функции до полного прогона, порог покрытия | [`hw4/README.md`](hw4/README.md) | `main` |
| 5 | Трекинг экспериментов | Каждый запуск записан в MLflow, настройки сравниваются таблицей | [`hw5/README.md`](hw5/README.md) | `hw5-mlflow` |
| 6 | Эксперименты и профилирование | Очередь прогонов в DVC и профилировщик: куда уходят время и память | [`hw6/README.md`](hw6/README.md) | `hw6-profiling` |
| 7 | Реестр и ONNX | У модели появляются версия и алиас, файл ONNX позволяет сервису работать без фреймворка обучения | [`hw7/README.md`](hw7/README.md) | `hw7-registry-onnx` |
| 8 | Docker | Два образа разного состава, кэш слоёв и подключение модели томом | [`hw8/README.md`](hw8/README.md) | `hw8-docker` |
| 9 | Docker Compose | Содержание вошло в ДЗ8 и ДЗ11 | отчёта нет | ветки нет |
| 10 | Kubernetes | Deployment держит число копий, Service даёт постоянное имя, раскатка и откат идут без простоя | [`hw10/README.md`](hw10/README.md) | `hw10-kubernetes` |
| 11 | Настройки, секреты и хранилище | ConfigMap, Secret и PVC отделяют настройки, ключ и модель от образа, квота ограничивает namespace | [`hw11/README.md`](hw11/README.md) | `hw11-kubernetes-config` |
| 12 | Непрерывная интеграция | Проверки на каждый коммит и на каждый pull request: линтер, четыре группы тестов, матрица и прогон пайплайна | [`hw12/README.md`](hw12/README.md) | `hw12-ci` |

ДЗ1–ДЗ4 лежат в `main`, причём ДЗ1 это отдельный uv-проект в каталоге `hw1/`
со своим `pyproject.toml`. Ссылки на отчёты ДЗ5–ДЗ12 открываются на ветках,
где эти каталоги есть, потому что в `main` их нет.

## Структура репозитория

Ниже полное состояние последней ветки, `hw12-ci`.

```text
.
├── README.md                   # эта страница, карта репозитория
├── pyproject.toml, uv.lock     # корневой uv-проект и зафиксированные версии
├── .python-version             # версия Python для uv
├── params.yaml                 # параметры пайплайна, общие для DVC и MLflow
├── dvc.yaml, dvc.lock          # пять стадий, их входы-выходы и хеши прогона
├── .gitignore, .dockerignore   # что не попадает в git и в контекст сборки
├── .dvcignore, .dvc/           # что DVC не отслеживает и его служебные файлы
├── src/mlops/                  # код проекта по ролям
│   ├── config.py, generate.py, data.py, metrics.py, provenance.py  # параметры, данные, метрики, версия данных
│   ├── model.py, train.py, evaluate.py   # пайплайн: сеть, обучение, оценка
│   ├── tracking.py, experiment.py, registry.py  # трекинг и реестр: запуски, версии, алиасы
│   ├── export.py               # экспорт: ONNX и проверка паритета
│   ├── serve.py, container_train.py  # сервис: API инференса и обучение в образе
│   ├── profiling.py, diagnostics.py, benchmark.py, debug.py  # диагностика
│   └── cli.py, exceptions.py, __main__.py  # общий вход, ошибки, запуск модулем
├── tests/                      # тесты от одной функции до полного прогона
│   ├── conftest.py, test_config.py, test_generate.py, test_data.py  # фикстуры и данные
│   ├── test_metrics.py, test_model.py, test_stages.py  # метрики, сеть, стадии
│   ├── test_e2e.py, test_tracking.py, test_registry.py, test_export.py  # прогон, трекинг, реестр, ONNX
│   ├── test_profiling.py, test_profiling_ext.py  # время, память, градиенты
│   └── test_serve.py, test_container_train.py  # сервис и обучение в образе
├── .github/workflows/ci.yml    # пайплайн непрерывной интеграции
├── docker/                     # образы обучения и инференса
│   ├── Dockerfile.train        # тренерский образ, две стадии, с torch
│   ├── Dockerfile.serve        # сервисный образ без torch
│   └── requirements-train.txt, requirements-serve.txt  # зависимости образов
├── k8s/                        # манифесты кластера
│   ├── kind-config.yaml        # четыре узла и публикация порта 30080
│   ├── namespace.yaml          # пространства stage и production
│   ├── pod.yaml                # голый под без владельца
│   ├── deployment.yaml         # три копии, пробы, лимиты, ссылки на настройки
│   ├── service.yaml            # постоянный адрес сервиса
│   ├── configmap.yaml, secret.yaml  # настройки и ключ доступа
│   ├── pvc.yaml, pv-example.yaml    # заявка на диск и справочный том
│   └── oom-demo.yaml, quota.yaml    # лимит памяти и квота на namespace
├── data/                       # артефакты пайплайна под DVC, в git не идут
├── hw1/                        # отдельный uv-проект первого задания
├── hw2/README.md               # ветки и Pull Request по Gitflow
├── hw3/README.md               # данные в DVC и стадии пайплайна
├── hw4/README.md               # тесты и покрытие
├── hw5/README.md               # трекинг экспериментов в MLflow
├── hw6/README.md               # очередь экспериментов и профилирование
├── hw7/README.md               # реестр моделей и экспорт в ONNX
├── hw8/README.md               # два образа, тома и кэш слоёв
├── hw10/README.md              # кластер kind, раскатка и откат
├── hw11/README.md              # настройки, секреты, том и квоты
└── hw12/README.md              # пайплайн непрерывной интеграции
```

Ветки `hw5-mlflow`..`hw12-ci` отличаются набором файлов и отчётов, полный
набор виден на последней ветке.

## Как запускать

Пайплайн. `uv sync` ставит зависимости из `uv.lock`, `dvc repro` проходит по
стадиям и берёт готовые результаты из кеша, если входы не менялись.

```bash
uv sync
uv run dvc repro
```

Трекинг. Сервер MLflow запускается в отдельной консоли и хранит записи в
SQLite, а команда `track` записывает прогон в MLflow.

```bash
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
set "MLFLOW_TRACKING_URI=http://127.0.0.1:5000" && uv run python -m mlops.cli track --run-name baseline-defaults
```

Сервис. Образ собирается без torch, модель монтируется в него только для
чтения, поэтому один образ обслуживает любую версию из реестра.

```bash
docker build -f docker/Dockerfile.serve -t mlops-serve:0.1.0 .
docker run -d --name mlops-serve -p 8000:8000 -v "%CD%/data:/models:ro" mlops-serve:0.1.0
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\": [[1.0, 2.0, 3.0]]}"
```

На Windows есть две особенности, обе про консоль, а не про сам проект.
Значение переменной берётся в кавычки, в форме `set "VAR=value"`, иначе в
конец значения попадёт пробел. Консоль работает в кодировке cp1251, поэтому
перед запуском выставляется `set "PYTHONIOENCODING=utf-8"`.

## Полная проверка

Тесты и линтеры:

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

DVC:

```bash
uv run dvc status
uv run dvc repro
uv run dvc exp list -A
```

MLflow и реестр:

```bash
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
set "MLFLOW_TRACKING_URI=http://127.0.0.1:5000" && uv run mlflow experiments search
uv run python -m mlops.cli onnx-predict --model data/model.onnx --features 1.0,2.0,3.0
```

Docker:

```bash
docker build -f docker/Dockerfile.serve -t mlops-serve:0.1.0 .
docker build -f docker/Dockerfile.train -t mlops-train:0.1.0 .
docker exec mlops-serve python -c "import torch"
```

Kubernetes:

```bash
kind create cluster --config k8s/kind-config.yaml
kind load docker-image mlops-serve:0.1.2 --name mlops
kubectl apply -f k8s/ -n stage
kubectl get nodes,deploy,pods,svc,pvc -n stage -o wide
curl -s -i http://localhost:30080/health
kubectl rollout history deployment/mlops-serve -n stage
```

## Про происхождение данных

Признаки синтетические, а закон, по которому считается цель, известен и
записан в отчётах. Поэтому метрики сравнимы между запусками: разница в r2
означает разницу в обучении, а не в наборе данных. На реальных данных так не
получится: правильное правило неизвестно и сравнение идёт вслепую.
