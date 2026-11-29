# Домашнее задание 11. Настройки, секреты и постоянное хранилище

Терентьева Вера

## Зачем это нужно

В ДЗ10 описание пода было жёстко вписано в манифест, а модель лежала в
ConfigMap, то есть в объекте Kubernetes для небольших текстовых данных; в отчёте
ДЗ10 было записано, что решение временное. Здесь три отдельные задачи: отделить
настройки от образа, чтобы один образ работал в разных средах; не хранить в
репозитории значения, которые нельзя показывать; дать поду настоящее хранилище,
содержимое которого переживает удаление пода. Общий вопрос у всех трёх один: что
из описания пода принадлежит окружению, а что самому приложению.

## ConfigMap: настройки, которые не секрет

ConfigMap это объект Kubernetes для небольших пар «ключ — значение», которые
приложение читает как переменные окружения или как файлы. В `k8s/configmap.yaml`
лежат `MLOPS_MODEL_PATH=/models/model.onnx` и `MLOPS_LOG_LEVEL=INFO`. Это
читаемые факты о развёртывании: они одинаковы для всех копий пода, и потому они
живут здесь, а не в образе. Образ собирается один раз и остаётся одинаковым
между средами, а различие сред задаётся манифестами. Связь с подом описана через
`valueFrom`, то есть «возьми значение не из литерала, а из другого объекта по
имени и ключу»:

```yaml
env:
  - name: MLOPS_MODEL_PATH
    valueFrom:
      configMapKeyRef:
        name: mlops-serve-config
        key: MLOPS_MODEL_PATH
```

```text
$ kubectl apply -f k8s/configmap.yaml -n stage
configmap/mlops-serve-config created
$ kubectl get configmap mlops-serve-config -n stage -o yaml
data:
  MLOPS_LOG_LEVEL: INFO
  MLOPS_MODEL_PATH: /models/model.onnx
```

В `data` ровно те две строки, что записаны в файле: Kubernetes не угадывает тип
и отдаёт значение строкой.

## Secret: значения, которые нельзя показывать

Аутентификации в сервисе до этого задания не было, и класть в Secret было
нечего, поэтому в сервис добавлена минимальная функциональность: необязательный
общий ключ.

Если `MLOPS_API_KEY` пуста или не задана, `POST /predict` работает без
заголовков, как раньше. Если непустая, та же ручка требует заголовок `X-API-Key`
с тем же значением и отвечает 401, когда заголовка нет или он неверный.
`GET /health` остаётся открытой при любом значении ключа, иначе пробы готовности
не проходили бы и поды не стали бы готовыми.

```text
$ curl -s -i -X POST http://localhost:30080/predict \
    -H "Content-Type: application/json" -d '{"features": [[1.0, 2.0, 3.0]]}'
HTTP/1.1 401 Unauthorized
{"detail":"missing or wrong X-API-Key header: this deployment requires the shared key from MLOPS_API_KEY"}
```

Тот же запрос с заголовком `X-API-Key: demo-key-123` отвечает `HTTP/1.1 200 OK`
и телом `{"predictions":[5.087316513061523],"n_rows":1}`.

Ключ сравнивается через `hmac.compare_digest`, а не через `==`: обычное сравнение
выходит из цикла на первом несовпавшем байте, и по времени ответа ключ можно
подбирать посимвольно.

Secret устроен как ConfigMap, но для значений, которые нельзя показывать. В
`k8s/secret.yaml` использован `stringData`: он принимает обычный текст, и
Kubernetes сам кодирует его в base64, то есть в способ записать двоичные данные
печатными символами. base64 не шифрование, он обратим одной командой, поэтому
настоящий секрет в git не хранят, а создают командой `kubectl create secret` или
через внешний менеджер секретов. В репозитории лежит только демонстрационное
значение `replace-me-with-the-real-key`. Два способа создания рядом,
декларативный из файла и императивный из литерала:

```text
$ kubectl apply -f k8s/secret.yaml -n stage
secret/mlops-serve-secret created
$ kubectl describe secret mlops-serve-secret -n stage
MLOPS_API_KEY:  28 bytes
$ kubectl create secret generic mlops-serve-secret \
    --from-literal=MLOPS_API_KEY=demo-key-123 -n stage
secret/mlops-serve-secret created
$ kubectl get secret mlops-serve-secret -n stage -o jsonpath="{.data.MLOPS_API_KEY}"
ZGVtby1rZXktMTIz
```

`ZGVtby1rZXktMTIz` это закодированное `demo-key-123`: двенадцать байт ключа
превратились в шестнадцать печатных символов, и всякий, у кого есть доступ к
кластеру, прочитает их обратно. Отсюда и правило про git.

Связь с подом идёт через `secretKeyRef`, то есть ссылку на объект по имени и
ключу:

```yaml
- name: MLOPS_API_KEY
  valueFrom:
    secretKeyRef: {name: mlops-serve-secret, key: MLOPS_API_KEY}
```

В манифесте стоит только ссылка: самого значения нет ни в `deployment.yaml`, ни
в образе, а внутри контейнера оно есть.

```text
$ kubectl exec mlops-serve-69548c7c7d-9w5m6 -n stage -- env | findstr MLOPS
MLOPS_MODEL_PATH=/models/model.onnx
MLOPS_APP_VERSION=0.1.2
MLOPS_LOG_LEVEL=INFO
MLOPS_API_KEY=demo-key-123
```

Переменные вида `MLOPS_SERVE_SERVICE_HOST` сюда не попали: это служебные
переменные, которые Kubernetes сам подставляет каждому поду.

## Хранилище: PV, PVC и StorageClass

PersistentVolume (PV) это конкретный кусок диска в кластере, который выделен под
данные. PersistentVolumeClaim (PVC) это заявка «дай мне столько-то места с
таким-то режимом доступа». StorageClass это правило, по которому кластер сам
создаёт PV под заявку, чтобы администратор не описывал каждый диск вручную.

```yaml
kind: PersistentVolumeClaim
metadata: {name: mlops-models}
spec:
  accessModes: [ReadWriteOnce]
  resources: {requests: {storage: 1Gi}}
```

`ReadWriteOnce` означает, что том подключается на чтение и запись в один узел.
Модель читают все копии сервиса, но режим говорит про узлы, а не про поды: три
пода на одном узле пользуются одним томом без конфликта. `storageClassName`
не указан, поэтому действует класс по умолчанию:

```text
$ kubectl get storageclass
standard (default)   rancher.io/local-path   Delete   WaitForFirstConsumer   112m
```

`WaitForFirstConsumer` объясняет первый статус заявки: пока потребителя нет,
класс не знает, на каком узле создавать локальный диск, и не создаёт его.

```text
$ kubectl get pvc -n stage
mlops-models   Pending                standard   1s
$ kubectl get pv
No resources found
```

Как только появляется под, который заявку монтирует, класс создаёт под неё
PersistentVolume, и заявка переходит в `Bound`:

```text
$ kubectl get pvc,pv -n stage
persistentvolumeclaim/mlops-models   Bound   pvc-3fe62e3e-f5d1-412c-8ca0-80fab0181075   1Gi   RWO   standard   17s
persistentvolume/pvc-3fe62e3e-...    1Gi     RWO     Delete   Bound   stage/mlops-models   standard   6s
```

Две строки это два объекта: заявка получила имя тома, том получил объём 1Gi, у
обоих `Bound`, а в колонке `CLAIM` видно, чья это заявка. Поэтому отдельный PV
вручную описывать не нужно, его создал класс. Ручной PV показан в
`k8s/pv-example.yaml` как справочный пример и в этом кластере не применяется:
там `hostPath`, то есть каталог на узле, и `persistentVolumeReclaimPolicy:
Retain`, а в kind `hostPath` указывает внутрь контейнера-узла.

## Модель переезжает из ConfigMap в том

В ДЗ10 граф лежал в ConfigMap, и там же было записано, что так делать нельзя.
ConfigMap предназначен для небольших текстовых настроек, а модель это артефакт:
у неё есть размер, версия и срок жизни, и она легко перерастает предел ConfigMap
в 1 МБ. `mount` это подключение тома к каталогу внутри контейнера; монтирование
осталось прежним по смыслу, поменялся источник:

```yaml
volumes:
  - name: models
    persistentVolumeClaim: {claimName: mlops-models}
volumeMounts:
  - name: models
    mountPath: /models/model.onnx
    subPath: model.onnx
    readOnly: true
```

`subPath` сужает монтирование до одного файла из тома: без него каталог тома
целиком закрыл бы `/models`, а сервису нужен один файл по конкретному имени.
Поэтому `mountPath` это путь файла, а не каталога. `readOnly: true` запрещает
контейнеру менять граф, хотя сервису запись и не нужна.

Файл положен в том по-настоящему, не через манифест: поднят одноразовый под,
который монтирует ту же заявку, и в него скопирован файл с рабочей машины.

```bash
kubectl run models-seed --image=busybox --restart=Never -n stage --overrides='
{"spec":{"containers":[{"name":"models-seed","image":"busybox","command":["sleep","3600"],
"volumeMounts":[{"name":"models","mountPath":"/models"}]}],
"volumes":[{"name":"models","persistentVolumeClaim":{"claimName":"mlops-models"}}]}}'
kubectl cp data/model.onnx stage/models-seed:/models/model.onnx
kubectl delete pod models-seed -n stage
```

```text
$ kubectl exec models-seed -n stage -- ls -l /models
-rw-rw-rw-    1 root     root          2348 Nov 29 09:44 model.onnx
$ kubectl exec models-seed -n stage -- wc -c /models/model.onnx
2348 /models/model.onnx
```

`kubectl cp` кладёт файл в том, а не в контейнер: контейнер после удаления пода
исчезает, том остаётся. Под сервиса видит тот же файл по прежнему пути:

```text
$ kubectl exec mlops-serve-69548c7c7d-9w5m6 -n stage -- ls -l /models/model.onnx
-rw-rw-rw- 1 root root 2348 Nov 29 09:44 /models/model.onnx
$ curl -s http://localhost:30080/health
{"status":"ok","model_path":"/models/model.onnx","n_features":3,"opset":20,"providers":["CPUExecutionProvider"]}
```

`n_features: 3` и `opset: 20` читаются из файла, то есть сервис работает с тем
графом, который лежит в томе, а `MLOPS_MODEL_PATH` по-прежнему приходит из
ConfigMap. Новый образ понадобился из-за проверки ключа: в `serve.py` она
появилась, а в узлах лежали `0.1.0` и `0.1.1`; собран `mlops-serve:0.1.2`.

## Данные переживают под

Перед удалением пода в том записан маркер `marker.txt`. Под удаляется, и новый
под на той же заявке читает файл:

```text
$ kubectl delete pod models-seed -n stage
pod "models-seed" deleted
$ kubectl get pvc -n stage
mlops-models   Bound   pvc-3fe62e3e-...   1Gi   RWO   standard   57s
$ kubectl exec models-read -n stage -- ls -l /models
-rw-r--r--    1 root     root            32 Nov 29 09:44 marker.txt
-rw-rw-rw-    1 root     root          2348 Nov 29 09:44 model.onnx
$ kubectl exec models-read -n stage -- cat /models/marker.txt
written by models-seed at 09:44
```

Заявка осталась `Bound` при нуле подов: том привязан к заявке, а не к поду.
В подах сервиса маркер не виден, и это тоже про `subPath`: под монтирует не
каталог, а один файл `model.onnx`. Том один и тот же, дерево монтирования разное.
Обратная сторона: удаляется заявка, а с ней и право на диск.

```text
$ kubectl delete pvc mlops-models -n stage
persistentvolumeclaim "mlops-models" deleted
$ kubectl scale deployment mlops-serve --replicas=0 -n stage
deployment.apps/mlops-serve scaled
$ kubectl get pv
NAME                                       CAPACITY   ACCESS MODES   RECLAIM POLICY   STATUS     CLAIM                STORAGECLASS
pvc-3fe62e3e-f5d1-412c-8ca0-80fab0181075   1Gi        RWO            Delete           Released   stage/mlops-models   standard
```

Пока заявку монтируют поды, она висит в `Terminating`; после масштабирования до
нуля удаление завершается. PV переходит в `Released`: данные ещё на месте, но
новый потребитель этот том не получит. Дальше действует политика возврата, и у
класса `standard` она `Delete`:

```text
$ kubectl get pv
No resources found
$ docker exec mlops-worker \
    sh -c "ls /var/local-path-provisioner/ | grep pvc-3fe62e3e || echo 'directory gone'"
directory gone
```

Каталог на узле тоже удалён: это цена политики `Delete`, защиты от случайного
удаления у этого класса нет. Чтобы данные остались, классу нужна политика
`Retain`, как в ручном примере, но тогда диски чистят вручную.

После проверки состояние восстановлено: заявка создана заново, модель и маркер
положены в новый том, Deployment вернулся к трём копиям.

```text
$ kubectl get pods,pvc -n stage
pod/mlops-serve-69548c7c7d-6wkvz   1/1   Running   0   2m53s
persistentvolumeclaim/mlops-models Bound   pvc-e7c31a05-...   1Gi   RWO   standard
```

## Лимиты ресурсов

`requests` это сколько ресурса гарантированно зарезервировано за подом, и по
этому числу планировщик выбирает узел: он ищет машину, где столько свободно.
`limits` это потолок, выше которого под не пустят, и следствия у двух ресурсов
разные: процессор замедляют, а память убивают. В `deployment.yaml` значения
остались с ДЗ10: `cpu: 100m/500m`, `memory: 128Mi/512Mi`.

Процессор. Лимит 500m при периоде 100000 мкс означает квоту 50000 мкс на каждые
100 мс: контейнер работает половину времени, остальное его останавливают. Путь
`/sys/fs/cgroup/cpu/cpu.stat` относится к cgroup v1, на ней и работают узлы.

```text
$ kubectl exec <pod> -n stage -- sh -c "cat /sys/fs/cgroup/cpu/cpu.stat"
nr_periods 206
nr_throttled 89
throttled_time 6277102000
```

`nr_periods` это число периодов, `nr_throttled` сколько из них контейнер
упирался в квоту, `throttled_time` суммарное время остановок в наносекундах.
Файл `cpu.cfs_quota_us` рядом содержит `50000`, то есть те самые 500m. После
тридцати секунд нагрузки внутри пода те же строки читаются второй раз:

```text
nr_periods 590
nr_throttled 391
throttled_time 23557149700
```

За это время добавилось 384 периода, из них 302 с троттлингом, а `throttled_time`
вырос с 6.3 до 23.6 секунды. Процесс считал и не падал, но получал примерно
половину ядра, потому что лимит 500m и есть половина ядра: за тридцать секунд
стенных часов он отработал около пятнадцати секунд процессорного времени.

Память. Лимит убивает, и это видно на отдельном поде с потолком `64Mi` и циклом,
который просит больше (`k8s/oom-demo.yaml`):

```text
$ kubectl get pod memory-hog -n stage
memory-hog   0/1     Error    2 (15s ago)   21s
$ kubectl get pod memory-hog -n stage \
    -o jsonpath="{.status.containerStatuses[0].lastState.terminated.reason}"
Error
$ kubectl describe pod memory-hog -n stage | findstr /i "Exit Code"
      Exit Code:    137
```

Код 137 это 128 плюс 9, то есть процесс получил `SIGKILL` от ядра. В самом поде
причина записана как `Error`, а не как `OOMKilled`, поэтому её читают в журнале
ядра узла:

```text
$ docker exec mlops-worker3 sh -c "dmesg | grep -i 'Memory cgroup out of memory' | tail -2"
Memory cgroup out of memory: Killed process 24451 (python) total-vm:79736kB,
  anon-rss:61944kB, file-rss:5496kB, shmem-rss:0kB, UID:1000 pgtables:196kB
  oom_score_adj:996
```

`anon-rss:61944kB` это почти 61 МиБ при лимите в 64 МиБ: следующий шаг цикла уже
не поместился. Поле `oom_memcg` указывает на cgroup этого контейнера, а не на
узел, то есть память кончилась внутри лимита. Число `oom_score_adj:996` тоже про
контейнер: kubelet поднимает его подам с `Burstable` QoS, чтобы при нехватке
памяти на узле первыми уходили они. С `restartPolicy: Always` kubelet перезапускает
контейнер, и `RESTARTS` растёт, пока под не удалят; здесь счётчик дошёл до
четырёх и под ушёл в `CrashLoopBackOff`. Демонстрационный под после съёмки вывода
удалён.

## Квоты на пространство имён

Лимиты действуют на один контейнер, а квота на всё пространство имён сразу.
ResourceQuota это потолок на сумму запросов и лимитов всех подов в одном
namespace, LimitRange это значения по умолчанию для контейнеров без своих
`requests` и `limits`.

```yaml
spec:
  hard:
    requests.cpu: "1"
    requests.memory: 1Gi
    limits.cpu: "2"
    limits.memory: 2Gi
    pods: "10"
```

Три копии сервиса занимают 300m и 384Mi по запросам, то есть квота примерно
втрое больше рабочего набора. Ограничивать нужно и запросы, и лимиты: без
`limits` под без потолка прошёл бы по счёту подов и мог занять весь узел.

```text
$ kubectl describe quota -n stage
Resource         Used    Hard
--------         ----    ----
limits.cpu       1500m   2
limits.memory    1536Mi  2Gi
pods             3       10
requests.cpu     300m    1
requests.memory  384Mi   1Gi
$ kubectl describe limitrange -n stage
Type        Resource  Min  Max  Default Request  Default Limit
Container   cpu       -    -    200m             500m
Container   memory    -    -    128Mi            512Mi
```

LimitRange подам сервиса ничего не подставляет, потому что у них всё написано
явно; он страхует случай, когда манифест забыл про ресурсы.

Проверка отказа, двадцать копий вместо трёх:

```text
$ kubectl scale deployment mlops-serve --replicas=20 -n stage
deployment.apps/mlops-serve scaled
$ kubectl describe rs -n stage | findstr /i "Desired Replicas Pods"
Replicas:       4 current / 20 desired
Pods Status:    3 Running / 1 Waiting / 0 Succeeded / 0 Failed
  ReplicaFailure   True    FailedCreate
  Warning  FailedCreate  replicaset-controller  Error creating: pods
  "mlops-serve-69548c7c7d-jn9xl" is forbidden: exceeded quota: stage-quota,
  requested: limits.cpu=500m,limits.memory=512Mi, used: limits.cpu=2,
  limits.memory=2Gi, limited: limits.cpu=2,limits.memory=2Gi
```

Планировщик тут не при чём, поды вообще не создаются: отказ выдаёт проверка
квоты при создании объекта и повторяется на каждой попытке ReplicaSet-а. Четыре
пода это предел, потому что 4 × 500m = 2 и `limits.cpu` выбран полностью.
Deployment остаётся с `20 desired`, а работает столько, сколько разрешила квота;
после проверки масштаб возвращён к трём.

## Проверка

Тесты запускаются без кластера и без DVC, потому что проверяют код сервиса.

```text
$ uv run pytest
src/mlops/serve.py               213     11    95%   ...
TOTAL                           2092    120    94%
Required test coverage of 85% reached. Total coverage: 94.26%
227 passed, 95 warnings in 83.38s (0:01:23)
```

227 тестов против 222 в ДЗ10. Пять новых проверяют ключ доступа: без ключа
`/predict` работает без заголовка, с ключом отвечает 401 без заголовка и с
неверным заголовком, отвечает 200 с верным, а `/health` открыт всегда. Покрытие
выросло с 94.23% до 94.26%, у `serve.py` оно 95%.

```text
$ uv run ruff check          -> All checks passed!
$ uv run ruff format --check  -> 50 files already formatted
$ uv run ty check             -> All checks passed!
$ uv run dvc status           -> Data and pipelines are up to date.
```

Кластер оставлен запущенным: четыре узла в `Ready`, в `stage` работают три копии
`mlops-serve:0.1.2`, заявка `mlops-models` в `Bound`, квота занята на 3 из 10
подов. Удалить среду и кластер:

```bash
kubectl delete -f k8s/
kind delete cluster --name mlops
```

Удаление манифестов уносит поды, заявку, квоту, ConfigMap и Secret, а вместе с
заявкой уходит и том: у класса `standard` политика возврата `Delete`.
