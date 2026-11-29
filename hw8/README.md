# Домашнее задание 8. Docker: обучение и инференс в контейнерах

Терентьева Вера

## Зачем контейнеры

`onnxruntime`, `numpy` и `torch` — это не чистый Python: внутри колеса лежит
скомпилированный C++, собранный под определённую `glibc`, определённую
архитектуру и определённый набор системных библиотек. Отсюда и берётся
классическое «у меня работает»: у автора и у читателя разные версии
`libstdc++`, а `pip install` этого не проверяет.

## Два образа вместо одного

Собраны два образа. Разница в размере и есть главный результат работы:

```text
REPOSITORY      TAG     IMAGE ID       CREATED          SIZE
mlops-train     0.1.0   5eb7fddeee92   2 minutes ago    2.7GB
mlops-serve     0.1.0   cfe10c27033    10 minutes ago   407MB
```

| Образ | Что внутри | Размер | Роль |
| --- | --- | --- | --- |
| `mlops-serve:0.1.0` | `fastapi`, `uvicorn`, `onnxruntime`, `numpy` и их зависимости | 407 МБ | сервис, работает постоянно |
| `mlops-train:0.1.0` | `torch`, `onnx`, `onnxruntime`, `mlflow`, `numpy`, `pyyaml` и их зависимости | 2.7 ГБ | задача, завершается и выходит |

Столбец `SIZE` показывает размер распакованного образа на диске, поэтому
отношение здесь 6.6 раза, а разрыв около 2.3 ГБ. Сжатые слои, которые реально
передаются при `docker pull`, дают те же 6 раз: 99 329 036 байт у сервиса и
595 768 572 у тренера. Вся разница — это `torch`, `onnx` и `mlflow`, которых в
сервисном образе нет.

Держать их раздельно нужно по двум причинам. У обучения и инференса разный
жизненный цикл: задача завершается с кодом 0, а сервис работает, пока его не
остановят, и масштабируется числом копий, а не числом запусков. И общий образ
заставил бы каждую копию сервиса тянуть фреймворк обучения, которым она не
пользуется, а вместе с ним и возможность однажды тихо начать его импортировать.

Состав сервисного образа проверяется списком пакетов, и в нём ровно 19 строк:

```text
annotated-doc, annotated-types, anyio, click, fastapi, flatbuffers, h11, idna,
numpy, onnxruntime, opentelemetry-api, packaging, protobuf, pydantic,
pydantic-core, starlette, typing-extensions, typing-inspection, uvicorn
```

Четыре из них — это сам сервис, остальные пятнадцать приехали как их
зависимости. Ни `torch`, ни `onnx`, ни `mlflow`, ни `dvc`, ни `pandas` здесь
нет.

## Что решено внутри Dockerfile

Оба файла целиком лежат в `docker/Dockerfile.serve` и `docker/Dockerfile.train`;
ниже только ключевые строки и причины, по которым строка выглядит именно так.

База `python:3.12-slim`, а не образ по умолчанию и не `alpine`. Полный образ
тянет компилятор и заголовки разработки, около гигабайта того, чем проект не
пользуется: `numpy`, `onnxruntime` и `pydantic` приезжают готовыми колёсами под
`manylinux`. `alpine` был бы меньше, но его `musl` — не та `libc`, под которую
эти колёса собраны, и `pip` начал бы собирать `numpy` и `onnxruntime` из
исходников: дольше, в итоге больше и менее воспроизводимо. Тег прибит к
минорной версии, потому что `latest` меняется под тем же именем, а образ должен
пересобираться в то же самое.

```dockerfile
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim
```


```dockerfile
COPY docker/requirements-serve.txt /app/requirements-serve.txt
RUN pip install --no-cache-dir --disable-pip-version-check -r /app/requirements-serve.txt
```

У тренера сборка в два этапа (multi-stage build): в первом этапе зависимости
ставятся во временный `virtualenv`, во втором образ начинается с чистого
`-slim` и получает только готовый `virtualenv`.

```dockerfile
COPY --from=builder /opt/venv /opt/venv
```

Так в поставляемый образ не попадают временные файлы `pip`, кэш сборки и
промежуточные слои, а `docker history` показывает одну копию `venv` вместо всей
установки. Работало бы и одной стадией, но тогда в образ уехал бы и сборочный
цех.

Колесо torch с PyPI содержит CUDA-библиотеки, которые здесь нечем занять,
поэтому установка идёт с дополнительного индекса CPU-сборок:

```dockerfile
RUN pip install --no-cache-dir --disable-pip-version-check \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /build/requirements-train.txt
```

Индекс дополнительный, без этого флага образ стал бы на несколько
гигабайт больше и падал бы на импорте там, где нет драйвера NVIDIA.

Процесс работает не от root, то есть не от администратора. В контейнере это
значит, что скомпрометированный сервис не получает прав на файлы ядра и на
записи в bind mount, а тренер не оставляет на хосте файлы, принадлежащие root.
`uid` и `gid` выбраны равными 1000, потому что это первый обычный пользователь
почти в любом дистрибутиве и в виртуальной машине Docker Desktop: файлы,
созданные в bind mount, остаются редактируемыми для пользователя хоста без
`sudo`.

```dockerfile
ARG APP_UID=1000
RUN groupadd --gid "${APP_GID}" appuser \
    && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /bin/sh appuser
USER appuser
```


Точка входа записана в exec-форме, то есть JSON-массивом: тогда сигнал
остановки доходит до приложения, а не до оболочки.

```dockerfile
CMD ["uvicorn", "mlops.serve:app", "--host", "0.0.0.0", "--port", "8000"]
```

`VOLUME ["/app/data"]` у тренера объявляет каталог артефактов точкой
монтирования. Этим файл фиксирует контракт: образ создаёт файлы в `/app/data`,
но не хранит их.

Отдельный файл `.dockerignore` перечисляет то, что не должно попасть в контекст
сборки. Всё, что там не исключено, уезжает демону и может оказаться в слое
образа, поэтому исключены `.venv` с Windows-бинарниками, `data/` с весами и
кэши, которые меняются на каждой правке.

## Модель не запекается в образ

Причина не в размере, потому что граф весит 2348 байт. Слой с весами прибивает
образ к одной версии модели: переобучение требовало бы пересборки, из одного
тега нельзя было бы отдать две версии, а старые веса остались бы в истории
слоёв навсегда, потому что слои только дописываются и не переписываются.

Вместо этого граф монтируется только для чтения в `/models`, и `/health`
называет, откуда он его взял:

```text
$ curl http://127.0.0.1:8000/health
HTTP/1.1 200 OK
content-type: application/json

{"status":"ok","model_path":"/models/model.onnx","n_features":3,"opset":20,"providers":["CPUExecutionProvider"]}
```

Здесь первая строка говорит, что сервис готов, `model_path` показывает
смонтированный файл, `n_features` и `opset` описывают граф, а `providers`
подтверждает, что считает процессор. Один и тот же образ обслуживает любую
версию, которую продвинул реестр, и пересборка для этого не нужна.

Построение сессии разбирает граф и строит план исполнения; делать это на каждый
запрос стоило бы дороже самого предсказания, которое занимает доли миллисекунды.
Отсюда следствие: если подменить файл под работающим контейнером, сервис
продолжит отвечать по старой копии до перезапуска. Новая модель — это новый контейнер, а не подмена файла под живым
процессом. Неудачи при загрузке при этом не кэшируются: если граф появился в
`/models` уже после старта, следующий запрос его подхватит.

## API сервиса

У сервиса два адреса. `/health` отвечает 200 с описанием модели или 503 с
текстом о том, что монтирование отсутствует. `/predict` принимает батч строк и
отвечает 200 с предсказаниями или 422, если число признаков не совпадает с
графом либо батч пустой.

```text
$ curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"features\": [[1.0, 2.0, 3.0]]}"
HTTP/1.1 200 OK
content-type: application/json

{"predictions":[5.087316513061523],"n_rows":1}
```

Здесь одно предсказание на одну строку, и `n_rows` повторяет размер батча,
поэтому клиент видит, что ответ соответствует запросу, а не потерялся по дороге.

```text
$ curl -X POST http://127.0.0.1:8000/predict -d "{\"features\": [[1.0, 2.0]]}"
HTTP/1.1 422 Unprocessable Entity
{"detail":"wrong feature count in row 0: expected 3, got 2"}

$ curl -X POST http://127.0.0.1:8000/predict -d "{\"features\": []}"
HTTP/1.1 422 Unprocessable Entity
{"detail":"features must not be empty: got 0 rows, expected at least 1"}
```

Оба сообщения называют и ожидание, и факт, и место ошибки, поэтому клиенту не
нужно читать код сервиса.

Если смонтировать модель забыли, сервис не падает:

```text
HTTP/1.1 503 Service Unavailable
{"status":"unavailable","model_path":"/models/model.onnx","error":"ONNX graph not found at /models/model.onnx. Mount it read-only, e.g. `-v <host>/data:/models:ro -e MLOPS_MODEL_PATH=/models/model.onnx`."}
```

Ответ 503 с текстом, называющим исправление, означает состояние «не готов», из
которого можно выйти: контейнер жив, продолжает отвечать и подхватит модель,
когда она появится. Это то, что нужно проверке готовности у оркестратора, а
цикл перезапусков такой возможности не даёт.

## Проверка в контейнере

Ответ контейнера совпадает с ответом на хосте, и это доказывает, что считает он
тот же граф, что лежит в `data/model.onnx`:

```text
> uv run python -m mlops.cli onnx-predict --model data/model.onnx --features 1.0,2.0,3.0
prediction: 5.087317
```

На хосте 5.087317, в контейнере 5.087316513061523, то есть одно и то же число,
разница только в том, сколько знаков печатает команда.

Скорость при этом разная. На одной и той же строке onnxruntime отвечает в
2.7–2.9 раза быстрее, чем torch, и это факт про накладные расходы вызова, а не
про лучшие вычисления: в сети 353 параметра, а torch на каждый запрос проходит
пять вызовов Python, тогда как сессия onnxruntime делает один вызов `run`. На
такой маленькой модели разница в вызовах и есть почти вся разница во времени.

Фреймворка обучения в образе нет:

```text
$ docker exec mlops-serve python -c "import torch"
Traceback (most recent call last):
  File "<string>", line 1, in <module>
ModuleNotFoundError: No module named 'torch'
```

Такой же проверкой закрыты `onnx`, `mlflow` и `dvc`. В образ скопированы только
`serve.py` и `__init__.py`, поэтому обучающий код нельзя импортировать случайно:
его там нет.

Права процесса и режим монтирования проверяются одной командой:

```text
$ docker exec mlops-serve /bin/sh -c "id; python -c 'import onnxruntime; print(onnxruntime.__version__)'"
uid=1000(appuser) gid=1000(appuser) groups=1000(appuser)
1.32.0

$ docker exec mlops-serve /bin/sh -c "touch /models/probe.txt; echo exit=$?"
touch: cannot touch '/models/probe.txt': Read-only file system
exit=1
```

Здесь `uid=1000(appuser)` говорит, что процесс не администратор, `1.32.0` —
что onnxruntime работает без пакета `onnx`, а `Read-only file system` с кодом 1
показывает, что запрет записи проверяет ядро на каждой попытке. Даже ошибка в
сервисе не сможет переписать граф на хосте.

Запросы видны в логах по одной строке на запрос:

```text
2026-11-29 07:22:13,533 INFO GET /health rows=0 status=200 5.1ms
2026-11-29 07:22:16,468 INFO POST /predict rows=1 status=200 12.2ms
2026-11-29 07:22:19,917 INFO POST /predict rows=1 status=422 2.7ms
```

Строки появляются сразу благодаря `PYTHONUNBUFFERED=1`: без него вывод в
контейнере буферизуется блоками, потому что терминала там нет.

## Тома и монтирование

Том, он же volume, — это хранилище вне контейнера: контейнер удаляют, данные
остаются. Томом управляет Docker, и он живёт отдельно от того контейнера,
который его использовал.

```text
$ docker volume create mlops-artifacts
$ docker run -d --name mlops-train-vol -v mlops-artifacts:/app/data mlops-train:0.1.0
$ docker wait mlops-train-vol  ->  0
$ docker rm mlops-train-vol
$ docker run --rm -v mlops-artifacts:/app/data alpine ls -l /app/data
total 132
-rw-r--r--    1 1000     1000          2348 Nov 29 07:23 model.onnx
-rw-r--r--    1 1000     1000          4221 Nov 29 07:23 model.pt
-rw-r--r--    1 1000     1000           118 Nov 29 07:23 metrics.json
```

Три вещи в этом выводе важны. Контейнера `mlops-train-vol` уже нет, а артефакты
на месте, потому что том живёт отдельно. Владелец файлов 1000:1000, а не root,
потому что каталог `/app/data` в образе создан с этим владельцем, и Docker
засевает пустой том из каталога образа вместе с правами. Читает том другой
образ, `alpine`, в котором нет ни torch, ни нашего кода: данные принадлежат
Docker, а не тренерскому образу.

Bind mount — это папка хоста, подключённая внутрь контейнера как есть, без
копирования:

```text
$ docker run --rm -v "%CD%/data:/app/data" mlops-train:0.1.0 python -m mlops.container_train --epochs 25 --no-track
parity      : rows=20 max_abs_diff=9.54e-07 atol=1e-05 PASS
artefacts   : 46539 bytes in /app/data
```

Каталог хоста изменился на месте: `history.csv` уменьшился с 18 690 до 1 545
байт, а суммарный размер артефактов с 104 689 до 46 539 байт, потому что прогон
был на 25 эпох вместо 300. Файлы никуда не копировались: каталог хоста и есть
каталог контейнера. Поэтому удаление внутри контейнера это удаление снаружи, и
именно поэтому у `/models` в сервисе стоит `:ro`.

## Кэш слоёв

Слой это результат одной инструкции Dockerfile; слои переиспользуются, поэтому
порядок инструкций влияет на скорость пересборки.

Правка одной строки в `serve.py` и повторная сборка:

```text
#8 [4/7] COPY docker/requirements-serve.txt /app/requirements-serve.txt
#8 CACHED
#9 [5/7] RUN pip install --no-cache-dir --disable-pip-version-check -r /app/requirements-serve.txt
#9 CACHED
#10 [6/7] COPY --chown=appuser:appuser src/mlops/serve.py src/mlops/__init__.py /app/src/mlops/
#10 DONE 0.1s
BUILD SECONDS: 5
```

Сборка заняла 5 секунд против 130.8 секунды холодной сборки. Причина в порядке
инструкций: `requirements-serve.txt` не менялся, поэтому его слой и слой с
`pip install` взяты из кэша целиком, вместе со всеми колёсами, а пересобрались
только два последних слоя. Если поменять порядок местами, каждая правка одной
строки переустанавливала бы все зависимости.

## Уборка места

Сначала состояние диска:

```text
$ docker system df
TYPE            TOTAL     ACTIVE    SIZE      RECLAIMABLE
Images          9         3         28.18GB   24.05GB (85%)
Containers      3         2         25.17MB   57.34kB (0%)
Local Volumes   2         0         102.6kB   102.6kB (100%)
Build Cache     148       0         20.84GB   20.84GB
```

Двадцать гигабайт кэша сборки при восьми гигабайтах памяти виртуальной машины
это не аномалия: в кэше лежит каждый слой обоих образов, включая промежуточный
этап `builder`, а `RECLAIMABLE` показывает, сколько из этого не нужно ни одному
активному образу.

Перед уборкой стоит посмотреть, что будет задето:

```text
$ docker ps -a
d8abb8362301   mlops-serve:0.1.0                  Up About a minute          mlops-serve
980f1c5d2832   mcp-servers-moosechem-mcp-server   Up 24 minutes              ...-1
053a7194630f   sigma-bextractor:latest            Exited (255) 8 weeks ago   metrics-service
```

В списке есть остановленный контейнер другого проекта, `metrics-service`.
Именно поэтому выполнены `docker builder prune` и `docker image prune`, а не
`docker system prune`: последняя удаляет все остановленные контейнеры, включая
чужие, и вернуть их было бы нечем.

```text
$ docker builder prune -f
$ docker image prune -f
Total reclaimed space: 0B

$ docker system df
TYPE            TOTAL     ACTIVE    SIZE      RECLAIMABLE
Images          9         3         8.465GB   4.335GB (51%)
Containers      3         2         25.17MB   57.34kB (0%)
Local Volumes   2         0         102.6kB   102.6kB (100%)
Build Cache     37        0         0B        0B
```

Освобождено 19.71 ГБ: 28.18 ГБ до уборки и 8.465 ГБ после, кэш сборки ушёл в
ноль при 148 записях до и 37 после. Ноль в строке `Total reclaimed space`
ожидаем для `image prune` без флага `-a`: удалять пришлось только висячие
образы без тегов, а их не было, поэтому активные и тегированные образы остались
на месте.

## Проверка

```bash
uv run pytest
```

```text
src\mlops\serve.py               199     11    94%
src\mlops\container_train.py     136      3    98%
TOTAL                           2078    120    94%
Required test coverage of 85% reached. Total coverage: 94.23%
================ 222 passed, 85 warnings in 101.97s (0:01:41) =================
```

222 теста при пороге покрытия 85 процентов. Новый код покрыт не хуже
остального: `serve.py` на 94 процента, `container_train.py` на 98. Непокрытые
строки в `serve.py` — это разбор испорченного protobuf и защитные ветки, которые
срабатывают только на битом файле.

Остальные гейты:

```text
uv run ruff check          -> All checks passed!
uv run ruff format --check -> 48 files already formatted
uv run ty check            -> All checks passed!
uv run dvc status          -> Data and pipelines are up to date.
```

`dvc status` чистый, потому что прогоны в контейнере писали артефакты в том и в
bind mount, а рабочее дерево после них возвращено в согласованное состояние.
