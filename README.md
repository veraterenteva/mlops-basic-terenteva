# mlops-basic-terenteva

### Студентка — Терентьева Вера Васильевна

Репозиторий домашних работ по дисциплине MLOps: от настройки проекта и
пайплайна до сервиса в кластере Kubernetes.

## О чём проект

Модель предсказывает одно число по трём входным признакам. Это регрессия, а не
классификация: модель не выбирает вариант из готового списка, а выдаёт
величину, которую можно сравнить с настоящей и посчитать ошибку. Отсюда и
набор метрик, mse, rmse, mae и r2 вместо accuracy, потому что доля верных
ответов требует готовых классов, а их в такой задаче нет.

Данные синтетические, и целевое значение в них считается по известной формуле
`y = 2.5·f0 − 1.5·f1 + 0.75·f2 + шум`. Когда закон известен, можно проверить
не только то, что модель выдала правдоподобное число, но и то, что она выучила
заложенное правило. На реальных данных правильного правила никто не знает, и по
одной метрике непонятно, ошиблась модель или в данных просто мало сигнала.

Проект собран слоями, и каждый слой появился потому, что предыдущего не
хватало:

- Git хранит код и параметры, но не данные: таблицы не лежат в репозитории,
  потому что они меняются и весят больше кода.
- DVC хранит данные и артефакты по хешам и описывает пайплайн стадиями (в
  текущей версии их пять: `generate`, `prepare`, `train`, `evaluate` и
  `export`), поэтому видно, какие файлы и параметры входят в каждый шаг.
- MLflow хранит записи о запусках: параметры, метрики по эпохам, итоговые
  метрики, теги о версии кода и данных, файлы.
- Реестр моделей над MLflow даёт имя и номер версии, поэтому сервис просит
  модель по имени, а не по номеру запуска.
- ONNX позволяет сервису работать без PyTorch, поэтому сервисный образ в шесть
  раз меньше тренерского.
- Docker даёт одинаковое окружение, Kubernetes держит нужное число копий и
  обновляет их без простоя, а ConfigMap, Secret и PVC отделяют настройки,
  секреты и данные от образа.

Работы идут цепочкой. Каждая следующая добавляет один слой поверх предыдущего
и ничего не выбрасывает, поэтому ранние результаты остаются рабочими.
Проверить это можно двумя способами: `dvc repro` проходит и при выключенном
сервере MLflow, а сервис отвечает и в образе, где PyTorch не установлен.

## Домашние задания

| № | Задание | Описание | Документация | Готово |
| --- | --- | --- | --- | --- |
| 1 | Python Project Setup | Отдельный uv-проект с окружением, линтером и тестами: с него начинается дисциплина зависимостей | [`hw1/README.md`](hw1/README.md) | ☑ |
| 2 | Git Branching | Ветки и Pull Request по Gitflow, поэтому главная ветка не собирает чужие правки напрямую | [`hw2/README.md`](hw2/README.md) | ☑ |
| 3 | DVC | Данные и артефакты уходят из git в DVC, а пайплайн собирается в стадии с явными входами и выходами | [`hw3/README.md`](hw3/README.md) | ☑ |
| 4 | Testing | Три уровня тестов от одной функции до полного прогона, порог покрытия держит регрессии | [`hw4/README.md`](hw4/README.md) | ☑ |
| 5 | Experiment Tracking | MLflow записывает каждый запуск, поэтому настройки сравниваются таблицей, а не памятью | [`hw5/README.md`](hw5/README.md) | ☑ |
| 6 | DVC-эксперименты и профилирование | DVC перебирает настройки очередью, а `torch.profiler` отвечает, куда уходят время и память | [`hw6/README.md`](hw6/README.md) | ☑ |
| 7 | Model Registry и ONNX | У модели появляются версия и алиас, а файл ONNX позволяет сервису работать без фреймворка обучения | [`hw7/README.md`](hw7/README.md) | ☑ |
| 8 | Docker | Два образа с разным составом: тренерский с torch и сервисный без него | [`hw8/README.md`](hw8/README.md) | ☑ |
| 10 | Kubernetes | Deployment держит число копий, Service даёт постоянное имя, раскатка и откат идут без простоя | [`hw10/README.md`](hw10/README.md) | ☑ |
| 11 | Настройки, секреты и хранилище | ConfigMap, Secret и PVC отделяют настройки, ключ и модель от образа, квота ограничивает namespace | [`hw11/README.md`](hw11/README.md) | ☑ |

Девятая работа посвящена docker compose; её содержание частично вошло в ДЗ8 и
ДЗ11, поэтому отдельного отчёта нет.

## Структура репозитория

```text
.
├── README.md                   # эта страница, точка входа в проект
├── pyproject.toml              # корневой uv-проект и настройки тестов, линтера, покрытия
├── uv.lock                     # зафиксированные версии всех зависимостей
├── params.yaml                 # параметры пайплайна, общие для DVC и MLflow
├── dvc.yaml                    # стадии и их входы-выходы: что чем пересобирается
├── dvc.lock                    # хеши последнего прогона, по ним видно версию данных
├── .gitignore                  # что не должно попадать в git
├── .dockerignore               # что не должно попадать в контекст сборки образа
├── src/mlops/                  # код проекта, по группам
│   ├── config.py, generate.py, data.py       # пайплайн: параметры, данные, подготовка
│   ├── model.py, train.py, evaluate.py       # пайплайн: сеть, обучение, метрики
│   ├── metrics.py, provenance.py             # пайплайн: счёт ошибки и версия данных
│   ├── tracking.py, experiment.py            # трекинг: запись запуска в MLflow
│   ├── registry.py                           # реестр: версии, алиасы, описания
│   ├── export.py                             # экспорт: ONNX и проверка паритета
│   ├── serve.py, container_train.py          # сервис: API инференса и обучение в образе
│   ├── profiling.py, diagnostics.py, benchmark.py, debug.py  # диагностика обучения
│   └── cli.py, exceptions.py, __main__.py    # общий вход, ошибки, запуск модулем
├── tests/                      # тесты от одной функции до полного прогона
│   ├── conftest.py             # общие фикстуры и временные каталоги
│   ├── test_config.py, test_generate.py, test_data.py, test_metrics.py  # параметры, данные, метрики
│   ├── test_model.py, test_stages.py         # сеть и несколько стадий вместе
│   ├── test_e2e.py, test_tracking.py         # весь прогон и запись запуска без сервера
│   ├── test_profiling.py, test_profiling_ext.py  # время, память, нормы градиентов
│   ├── test_registry.py, test_export.py      # версии, алиасы, паритет с ONNX
│   └── test_serve.py, test_container_train.py  # сервис без кластера и обучение в образе
├── docker/                     # образы обучения и инференса
│   ├── Dockerfile.train        # тренерский образ, сборка в две стадии, с torch
│   ├── Dockerfile.serve        # сервисный образ без torch
│   ├── requirements-train.txt  # зависимости обучения
│   └── requirements-serve.txt  # зависимости сервиса
├── k8s/                        # манифесты кластера
│   ├── kind-config.yaml        # четыре узла и публикация порта 30080
│   ├── namespace.yaml          # отдельные пространства stage и production
│   ├── pod.yaml                # голый под без владельца
│   ├── deployment.yaml         # три копии, пробы, лимиты и ссылки на настройки
│   ├── service.yaml            # постоянный адрес сервиса
│   ├── configmap.yaml          # настройки, которые не секрет
│   ├── secret.yaml             # ключ доступа для /predict
│   ├── pvc.yaml                # заявка на диск, где лежит модель
│   ├── pv-example.yaml         # справочный пример ручного тома
│   ├── oom-demo.yaml           # под, который упирается в лимит памяти
│   └── quota.yaml              # квота и значения по умолчанию для контейнеров
├── data/                       # артефакты пайплайна под DVC, в git не попадают
├── hw1/                        # отдельный uv-проект первого задания
├── hw2/README.md               # ветки и Pull Request по Gitflow
├── hw3/README.md               # данные в DVC и стадии пайплайна
├── hw4/README.md               # тесты и покрытие
├── hw5/README.md               # трекинг экспериментов в MLflow
├── hw6/README.md               # очередь экспериментов и профилирование
├── hw7/README.md               # реестр моделей и экспорт в ONNX
├── hw8/README.md               # два образа, тома и кэш слоёв
├── hw10/README.md              # кластер kind, раскатка и откат
└── hw11/README.md              # настройки, секреты, том и квоты
```

## Как запускать

Пайплайн. `uv sync` ставит зависимости из `uv.lock`, `dvc repro` проходит по
стадиям и берёт готовые результаты из кеша, если входы не менялись.

```bash
uv sync
uv run dvc repro
```

Трекинг. Сервер MLflow запускается в отдельной консоли и хранит записи в
SQLite, а `track` прогоняет пайплайн и записывает результат запуском.

```bash
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
set "MLFLOW_TRACKING_URI=http://127.0.0.1:5000" && uv run python -m mlops.cli track --run-name baseline-defaults
```

Сервис. Образ собирается без torch, модель монтируется в него только для
чтения, поэтому один и тот же образ обслуживает любую версию из реестра.

```bash
docker build -f docker/Dockerfile.serve -t mlops-serve:0.1.0 .
docker run -d --name mlops-serve -p 8000:8000 -v "%CD%/data:/models:ro" mlops-serve:0.1.0
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\": [[1.0, 2.0, 3.0]]}"
```

На Windows есть две особенности, обе про консоль, а не про проект. Значение
переменной окружения нужно брать в кавычки, в форме `set "VAR=value"`, иначе в
конец значения попадёт пробел и адрес перестанет открываться. Кроме того,
консоль работает в кодировке cp1251, а MLflow печатает символы, которых в ней
нет, поэтому перед запуском стоит выставить `PYTHONIOENCODING=utf-8`.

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
docker run -d --name mlops-serve -p 8000:8000 -v "%CD%/data:/models:ro" mlops-serve:0.1.0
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
kubectl delete -f k8s/ && kind delete cluster --name mlops
```

## Про происхождение данных

Признаки синтетические, а закон, по которому считается цель, известен и
записан в отчётах. Поэтому метрики сравнимы между запусками: разница в r2
означает разницу в обучении, а не в наборе данных, и лишний шум не приезжает
вместе с новой таблицей. На реальных данных так не получится, потому что там
неизвестно правильное правило и сравнение идёт вслепую.
