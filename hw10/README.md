# Домашнее задание 10. Kubernetes: кластер и раскатка

Терентьева Вера

## Зачем Kubernetes после Docker

В ДЗ8 сервис поднимался одной командой `docker run` на одной машине. Пока
машина одна и её никто не выключает, этого достаточно. Docker запускает
процесс в контейнере и на этом заканчивает: если процесс упал, поднимать его
заново некому; если копий нужно три, их запускают тремя командами вручную;
если вышла новая версия, старую надо остановить, и на время замены сервис
недоступен.

Kubernetes описывает желаемое состояние и сам приводит к нему набор машин.
Кластер, то есть набор машин, которыми управляет один Kubernetes,
перезапускает упавшие контейнеры, держит заданное число копий, распределяет
между ними трафик и обновляет версии постепенно, не выключая сервис целиком.
Ключевое слово здесь «декларативно»: в манифесте записано «хочу три копии
этого образа», а не «запусти три контейнера». Разницу видно на любом сбое:
команду запуска никто не повторяет, а желаемое состояние остаётся в силе,
поэтому Kubernetes сам возвращает кластер к нему.

## Кластер на своей машине

kind расшифровывается как Kubernetes in Docker: узлы кластера это обычные
Docker-контейнеры на машине. Узел (node) это одна машина кластера, здесь один
Docker-контейнер. Часть узлов составляет контрольную плоскость (control
plane): она принимает команды и хранит состояние кластера. Остальные узлы
называются worker-ами, они запускают поды. Под (pod) это одна или несколько
копий контейнера, которые запускаются вместе и делят сеть.

```text
$ kubectl get nodes -o wide
NAME                  STATUS   ROLES           AGE   VERSION   INTERNAL-IP   OS-IMAGE                         KERNEL-VERSION                       CONTAINER-RUNTIME
mlops-control-plane   Ready    control-plane   74s   v1.32.2   172.19.0.2    Debian GNU/Linux 12 (bookworm)   5.15.167.4-microsoft-standard-WSL2   containerd://2.0.3
mlops-worker          Ready    <none>          59s   v1.32.2   172.19.0.3    Debian GNU/Linux 12 (bookworm)   5.15.167.4-microsoft-standard-WSL2   containerd://2.0.3
mlops-worker2         Ready    <none>          59s   v1.32.2   172.19.0.5    Debian GNU/Linux 12 (bookworm)   5.15.167.4-microsoft-standard-WSL2   containerd://2.0.3
mlops-worker3         Ready    <none>          59s   v1.32.2   172.19.0.4    Debian GNU/Linux 12 (bookworm)   5.15.167.4-microsoft-standard-WSL2   containerd://2.0.3
```

Четыре строки это четыре узла, все в состоянии `Ready`. Важнее колонка
`KERNEL-VERSION`: ядро у всех четырёх то же самое, `5.15.167.4-microsoft-standard-WSL2`,
и это ядро виртуальной машины Docker Desktop. Если бы каждый узел был
отдельной виртуальной машиной, у него было бы своё ядро, и оно отличалось бы
от ядра хоста. Совпадение и есть доказательство, что узел это контейнер.
Снаружи то же самое видно через `docker ps`: четыре строки с именем
`mlops-control-plane`, `mlops-worker`, `mlops-worker2`, `mlops-worker3` и
образом `kindest/node:v1.32.2`.

## Версия узла закреплена

kind по умолчанию ставит самый новый Kubernetes, а этот Kubernetes не
запускается под cgroup v1, поэтому версия узла закреплена в конфигурации
кластера. В `k8s/kind-config.yaml` указан образ `kindest/node:v1.32.2`.
Версия закреплена потому, что кластер должен пересобираться в то же самое:
тег по умолчанию зависит от версии бинарника kind, и его обновление молча
поменяло бы Kubernetes в проекте. Версия `1.32.2` совпадает по минорной
версии с установленным `kubectl`, а расхождение минорных версий клиента и
сервера даёт непонятные ошибки вида «поле не распознано».

## Образ внутри кластера

У каждого узла своё хранилище образов, то есть своя копия собранных образов,
из которой он запускает контейнеры. Образ не отправляется в хранилище
образов, а копируется прямо в узлы:

```text
$ kind load docker-image mlops-serve:0.1.0 --name mlops
Image: "mlops-serve:0.1.0" ... not yet present on node "mlops-control-plane", loading...
Image: "mlops-serve:0.1.0" ... not yet present on node "mlops-worker2", loading...
Image: "mlops-serve:0.1.0" ... not yet present on node "mlops-worker3", loading...
Image: "mlops-serve:0.1.0" ... not yet present on node "mlops-worker", loading...
```

Четыре строки это четыре узла. Копировать нужно во все, потому что планировщик
может поставить под на любой из них. Отсюда `imagePullPolicy: IfNotPresent`:
если поставить `Always`, узел пойдёт в Docker Hub, а там нашего образа нет,
и под останется в `ImagePullBackOff`. `IfNotPresent` означает «возьми копию,
которая уже лежит на этом узле», и это ровно то, что сделал `kind load`.

## Откуда в поде берётся модель

Граф весит 2348 байт. Для демонстрации он положен в ConfigMap, то есть в
объект Kubernetes для небольших текстовых данных размером до 1 МБ:

```bash
kubectl create configmap mlops-model -n stage --from-file=model.onnx=data/model.onnx
```

В `k8s/deployment.yaml` этот ConfigMap смонтирован файлом по `subPath`:
`/models/model.onnx` это ровно тот путь, который сервис читает с ДЗ8, поэтому
`MLOPS_MODEL_PATH` не пришлось менять. `subPath` нужен потому, что без него
ConfigMap монтируется каталогом, а нам нужен один файл по конкретному имени.

Для настоящей модели так делать нельзя. ConfigMap не предназначен для
двоичных данных и хранится в базе состояния кластера, а модель в реальности
занимает десятки и сотни мегабайт. В рабочем кластере модель приезжает из
объектного хранилища или с тома (PersistentVolumeClaim), который будет в ДЗ11.
Решение с ConfigMap временное, замена на постоянное это замена блока
`configMap` на `persistentVolumeClaim` при том же `mountPath`.

## Под и Deployment

Под, созданный из манифеста напрямую, никем не управляется: у него нет
владельца, который хранил бы желаемое число копий. Он запускается и работает,
но после удаления исчезает навсегда:

```text
$ kubectl get pods -n stage -o wide
NAME                     READY   STATUS    RESTARTS   AGE   IP           NODE
mlops-serve-standalone   1/1     Running   0          12s   10.244.3.2   mlops-worker2
$ kubectl delete pod mlops-serve-standalone -n stage
pod "mlops-serve-standalone" deleted
$ kubectl get pods -n stage
No resources found in stage namespace.
```

Deployment это описание «сколько копий пода должно работать», и Kubernetes сам
поддерживает это число. Тот же манифест, применённый как Deployment, даёт три
пода, и удаление одного из них ничего не меняет в итоге:

```text
$ kubectl get deploy,pods -n stage -o wide
NAME                          READY   UP-TO-DATE   AVAILABLE   AGE
deployment.apps/mlops-serve   3/3     3            3           22s

NAME                               READY   STATUS    AGE   IP           NODE
pod/mlops-serve-6cbfd88864-gddsq   1/1     Running   21s   10.244.1.2   mlops-worker3
pod/mlops-serve-6cbfd88864-jg89v   1/1     Running   21s   10.244.3.3   mlops-worker2
pod/mlops-serve-6cbfd88864-s4ggs   1/1     Running   21s   10.244.2.2   mlops-worker
```

В колонке `NODE` три разных узла. Каждый под просит `100m` процессора и
`128Mi` памяти, и все три поместились бы на одном узле. Планировщик разложил
их по разным узлам сам, потому что так он оценивает размещение, но правила,
которое это запрещало бы нарушить, в манифесте нет.

Владельцы видны в метаданных: под принадлежит ReplicaSet-у, а ReplicaSet
принадлежит Deployment-у. ReplicaSet это объект, который Deployment создаёт и
который считает копии пода; Deployment его создаёт и удаляет при каждой смене
шаблона.

```text
$ kubectl get pod mlops-serve-6cbfd88864-gddsq -n stage -o jsonpath="{.metadata.ownerReferences}"
[{"kind":"ReplicaSet","name":"mlops-serve-6cbfd88864",...}]
$ kubectl get rs mlops-serve-6cbfd88864 -n stage -o jsonpath="{.metadata.ownerReferences}"
[{"kind":"Deployment","name":"mlops-serve",...}]
```

Число в имени `6cbfd88864` это хеш шаблона пода. Новый шаблон даёт новый хеш
и новый ReplicaSet, а старый остаётся с нулём копий, чтобы было куда
откатиться.

Три копии выбраны потому, что при трёх можно потерять одну и сохранить
работоспособность, и потому что worker-ов тоже три: тогда видно, как копии
расходятся по машинам. Одна копия не переживает падения пода, две не дают
запаса на время раскатки.

## Самовосстановление

Удалим один под и посмотрим, что произойдёт:

```text
$ kubectl delete pod mlops-serve-6cbfd88864-s4ggs -n stage
pod "mlops-serve-6cbfd88864-s4ggs" deleted
$ kubectl get pods -n stage -o wide
NAME                           READY   STATUS    AGE   IP           NODE
mlops-serve-6cbfd88864-gddsq   1/1     Running   35s   10.244.1.2   mlops-worker3
mlops-serve-6cbfd88864-hl662   0/1     Running   3s    10.244.2.3   mlops-worker
mlops-serve-6cbfd88864-jg89v   1/1     Running   35s   10.244.3.3   mlops-worker2
```

Новый под появился за три секунды, и число живых подов не опускалось до
двух. События показывают источник нового пода:

```text
Normal  Killing           pod/mlops-serve-6cbfd88864-s4ggs    Stopping container mlops-serve
Normal  Scheduled         pod/mlops-serve-6cbfd88864-hl662    Successfully assigned ... to mlops-worker
Normal  SuccessfulCreate  replicaset/mlops-serve-6cbfd88864   Created pod: mlops-serve-6cbfd88864-hl662
```

Создание испущено ReplicaSet-ом, а не обработчиком события удаления. Работает
контроллер, то есть часть Kubernetes, которая сравнивает желаемое состояние с
фактическим и исправляет расхождение: он видит «должно быть три», «сейчас
два», и добавляет один под. Удаление это просто самый заметный способ сделать
так, чтобы «есть» стало меньше «должно быть»; упавший процесс или
отключившийся узел дадут тот же результат.

## Масштабирование

Число копий меняется у Deployment:

```text
$ kubectl scale deployment mlops-serve --replicas=5 -n stage
deployment.apps/mlops-serve scaled
$ kubectl get rs -n stage
NAME                     DESIRED   CURRENT   READY   AGE
mlops-serve-6cbfd88864   5         5         5       57s
```

Попробуем уменьшить ReplicaSet напрямую, в обход Deployment:

```text
$ kubectl scale rs mlops-serve-6cbfd88864 --replicas=2 -n stage
replicaset.apps/mlops-serve-6cbfd88864 scaled
$ kubectl get rs -n stage
NAME                     DESIRED   CURRENT   READY   AGE
mlops-serve-6cbfd88864   5         5         5       83s
```

Команда сработала, два пода успели уйти в `Terminating`, но следующий проход
Deployment вернул прежнее число: источник истины это его `spec.replicas`, а у
ReplicaSet значение производное. Через несколько секунд в таблице снова
`5 5 5`. Масштаб меняют у владельца.

## Раскатка и откат

Rolling update значит, что новая копия сначала поднимается и становится
готовой, и только потом гасится старая, поэтому сервис всё время доступен.
В манифесте это задано двумя числами. `maxUnavailable: 0` запрещает выключать
рабочую копию ради ещё не поднявшейся. `maxSurge: 1` разрешает на время
раскатки одну лишнюю копию, чтобы новой было куда встать.

Сначала неудачная раскатка: тег `0.2.0` не собран и никуда не загружен.

```text
$ kubectl set image deployment/mlops-serve mlops-serve=mlops-serve:0.2.0 -n stage
deployment.apps/mlops-serve image updated
$ kubectl get deploy -n stage
NAME          READY   UP-TO-DATE   AVAILABLE   AGE
mlops-serve   3/3     1            3           2m14s
$ kubectl get pods -n stage -o wide
NAME                           READY   STATUS             AGE     NODE
mlops-serve-694db94b87-lx5tj   0/1     ImagePullBackOff   26s     mlops-worker
mlops-serve-6cbfd88864-gddsq   1/1     Running            2m13s   mlops-worker3
mlops-serve-6cbfd88864-jg89v   1/1     Running            2m13s   mlops-worker2
mlops-serve-6cbfd88864-ml9jc   1/1     Running            73s     mlops-worker
```

`READY 3/3` при одном поде в `ImagePullBackOff` это и есть защита, о которой
говорит `maxUnavailable: 0`. Три старых пода продолжают обслуживать трафик,
потому что убрать здоровую копию ради нерабочей стратегия не разрешает.
`UP-TO-DATE: 1` означает, что новой версией пока является только один под:
раскатка остановилась на первом шаге и будет стоять, пока её не отменят.

Откат возвращает предыдущий шаблон:

```text
$ kubectl rollout undo deployment/mlops-serve -n stage
deployment.apps/mlops-serve rolled back
$ kubectl describe deploy mlops-serve -n stage | findstr /i /c:"Image:" /c:"Replicas"
Replicas:               3 desired | 3 updated | 3 total | 3 available | 0 unavailable
    Image:      mlops-serve:0.1.0
```

`rollout undo` не передеплоивает файл и не удаляет неудачную попытку. Он
создаёт новую ревизию с шаблоном предыдущей, поэтому история после отката
становится длиннее, а не короче.

Теперь настоящая раскатка на `0.1.1`. Два снимка с интервалом в восемь секунд:

```text
NAME                           READY   STATUS              AGE     NODE
mlops-serve-59b47d685c-z6crd   0/1     ContainerCreating   1s      mlops-worker3
mlops-serve-6cbfd88864-gddsq   1/1     Running             6m28s   mlops-worker3
mlops-serve-6cbfd88864-jg89v   1/1     Running             6m28s   mlops-worker2
mlops-serve-6cbfd88864-ml9jc   1/1     Running             5m28s   mlops-worker
$ kubectl get rs -n stage
mlops-serve-59b47d685c   1         1         0       1s
mlops-serve-694db94b87   0         0         0       4m42s
mlops-serve-6cbfd88864   3         3         3       6m29s
```

```text
NAME                           READY   STATUS    AGE
mlops-serve-59b47d685c-z6crd   1/1     Running   13s
mlops-serve-59b47d685c-zj5ls   0/1     Running   5s
mlops-serve-6cbfd88864-jg89v   1/1     Running   6m40s
mlops-serve-6cbfd88864-ml9jc   1/1     Running   5m40s
$ kubectl get rs -n stage
mlops-serve-59b47d685c   2         2         1       14s
mlops-serve-6cbfd88864   2         2         2       6m42s
```

Два ReplicaSet-а с ненулевым числом копий одновременно это и есть rolling
update в одной таблице. Старый, `6cbfd88864` с образом `0.1.0`, уходит
`3 → 2 → 0`, новый, `59b47d685c` с `0.1.1`, приходит `0 → 1 → 2 → 3`. Третий,
`694db94b87`, остался с нулём после неудачной попытки.

История ревизий:

```text
$ kubectl rollout history deployment/mlops-serve -n stage
REVISION  CHANGE-CAUSE
2         <none>
3         <none>
4         <none>
```

Если раскрыть ревизии, видно, что ревизия 2 это `0.2.0`, ревизия 3 это
`0.1.0` после отката, ревизия 4 это `0.1.1`. Первой ревизии в списке нет,
потому что откат израсходовал её: он создал новую ревизию с тем же шаблоном.

Что новый под несёт новую версию, проверяется переменной внутри пода:

```text
$ kubectl exec mlops-serve-59b47d685c-z6crd -n stage -- env | findstr /i MLOPS
MLOPS_MODEL_PATH=/models/model.onnx
MLOPS_APP_VERSION=0.1.1
MLOPS_LOG_LEVEL=INFO
```

`MLOPS_APP_VERSION` появилась в образе `0.1.1` как переменная окружения, а не
только как метка образа: метку видно лишь на той машине, где лежит образ, а
переменную можно прочитать из работающего пода.

## Service и как до него дойти

Service это постоянное имя и адрес внутри кластера, за которым стоят
меняющиеся поды. Адреса подов меняются при каждой раскатке и каждом
восстановлении, а имя остаётся.

```text
$ kubectl get svc -n stage -o wide
NAME          TYPE       CLUSTER-IP      PORT(S)        SELECTOR
mlops-serve   NodePort   10.96.136.179   80:30080/TCP   app=mlops-serve
$ kubectl get endpoints -n stage
NAME          ENDPOINTS
mlops-serve   10.244.1.5:8000,10.244.2.7:8000,10.244.3.5:8000
```

`endpoints` это доказательство связи: три адреса, три копии. Связь держится
только на метке `app=mlops-serve`, других ссылок на Deployment у Service нет.

Выбран NodePort, то есть порт на каждой машине кластера, через который сервис
доступен снаружи. LoadBalancer здесь не подходит: на локальном кластере нет
балансировщика облака, и такой сервис остался бы без адреса навсегда. Строка
`extraPortMappings` в конфигурации kind публикует порт 30080 из контейнера
узла на Windows, поэтому сервис доступен с хоста:

```text
$ curl -s -i http://localhost:30080/health
HTTP/1.1 200 OK
server: uvicorn
content-length: 112
content-type: application/json

{"status":"ok","model_path":"/models/model.onnx","n_features":3,"opset":20,"providers":["CPUExecutionProvider"]}
```

Отсюда видно, что работает тот же граф, что в ДЗ7 и ДЗ8: три признака и
`opset 20` читаются из файла модели.

Внутри кластера сервис находится по имени, а не по адресу:

```text
$ kubectl exec mlops-serve-59b47d685c-z6crd -n stage -- python -c "..."
resolve: 10.96.136.179
HTTP 200
```

Имя `mlops-serve.stage.svc.cluster.local` разрешается в адрес сервиса,
`10.96.136.179`, тот же, что в `get svc`. Имя ведёт не на конкретный под, а
на виртуальный адрес, за которым стоят правила переадресации. Поэтому поды
находят друг друга по имени: адреса подов меняются постоянно, а имя нет.

## Namespaces

Namespace это логическая папка внутри кластера, чтобы группы объектов не
мешали друг другу. Здесь их две: `stage` для проверки и `production` для
рабочей версии. Одинаковые имена в них не конфликтуют, а убрать среду можно
одной командой, не задев соседнюю.

Манифест сервиса дословно во вторую среду применить нельзя:

```text
$ kubectl apply -f k8s/service.yaml -n production
The Service "mlops-serve" is invalid: spec.ports[0].nodePort: Invalid value: 30080: provided port is already allocated
```

Отказ объясняется тем, что NodePort это порт на машине, а не внутри
пространства имён: узлы у обеих сред общие. Поэтому для production порт взят
другой, `30081`. Namespace разделяет имена и правила, но не порты и не
процессор с памятью узла.

Обе среды живут на одних и тех же узлах:

```text
$ kubectl get pods -A -o wide | findstr /i mlops
production  mlops-serve-6cbfd88864-442zr  1/1  Running  10.244.2.8  mlops-worker
production  mlops-serve-6cbfd88864-tfnxg  1/1  Running  10.244.3.7  mlops-worker2
production  mlops-serve-6cbfd88864-vt7mq  1/1  Running  10.244.1.6  mlops-worker3
stage       mlops-serve-59b47d685c-wxkmp  1/1  Running  10.244.2.7  mlops-worker
stage       mlops-serve-59b47d685c-z6crd  1/1  Running  10.244.1.5  mlops-worker3
stage       mlops-serve-59b47d685c-zj5ls  1/1  Running  10.244.3.5  mlops-worker2
```

Шесть подов, две независимые группы по три, и обе разложены по трём
worker-ам. Видно и различие версий: в stage живёт `59b47d685c` с `0.1.1`, в
production остался `6cbfd88864` с `0.1.0`. В stage раскатка и проверка уже
прошли, production ждёт.

Удаление подов в production не трогает stage:

```text
$ kubectl delete pods -l app=mlops-serve -n production
$ kubectl get pods -n stage
mlops-serve-59b47d685c-wxkmp   1/1     Running   0          3m23s
mlops-serve-59b47d685c-z6crd   1/1     Running   0          3m40s
mlops-serve-59b47d685c-zj5ls   1/1     Running   0          3m32s
```

Имена и возраст подов stage те же, что до команды. Поды production при этом
вернулись, потому что Deployment владеет ими и в своей области. Namespace
изолирует имена, но не железо: упавший узел заденет обе среды.

## Проверка

```bash
uv run pytest
```

```text
TOTAL                           2079    120    94%
Required test coverage of 85% reached. Total coverage: 94.23%
222 passed, 85 warnings in 82.02s (0:01:22)
```

222 теста и покрытие 94.23% при пороге 85%. Числа те же, что в ДЗ8, потому
что ни один файл Python в этом задании не менялся. Изменения только в
YAML-манифестах, в отчёте и в одной инструкции `ENV` в
`docker/Dockerfile.serve`, где версия приложения стала доступна внутри
контейнера.

Остальные проверки:

```text
uv run ruff check          -> All checks passed!
uv run ruff format --check -> 50 files already formatted
uv run ty check            -> All checks passed!
uv run dvc status          -> Data and pipelines are up to date.
```

Кластер оставлен запущенным для ДЗ11: все четыре узла в `Ready`, а образы
`mlops-serve:0.1.0` и `0.1.1` уже лежат в хранилищах всех узлов, поэтому
повторный `kind load` не понадобится. Удалить кластер можно одной командой:

```bash
kind delete cluster --name mlops
```
