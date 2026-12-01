# Alibaba Microservices Trace v2021

Источник и схема полей доступны в [репозитории Alibaba](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2021). Берём первые три архива из [официального списка](https://raw.githubusercontent.com/alibaba/clusterdata/master/cluster-trace-microservices-v2021/fetchData.sh). Имена, размеры и SHA-256 зафиксированы в `manifest.tsv`.

Из корня `final/`:

```bash
cd text_tasks/alibaba-call-graphs-qwen/data
for i in 0 1 2; do
  curl -fL --retry 2 -O "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2021MicroservicesTraces/MSCallGraph/MSCallGraph_${i}.tar.gz" || exit 1
done
shasum -a 256 MSCallGraph_*.tar.gz
```

Сверьте контрольные суммы с `manifest.tsv`. Архивы занимают около 483 МиБ. В каждом есть один одноимённый CSV, до 1,44 ГБ после распаковки. Читайте его потоком. Реальный заголовок `,traceid,timestamp,rpcid,um,rpctype,dm,interface,rt`. Несколько записей могут описывать один вызов. Для этой метрики достаточно объединить множества идентификаторов `um` и `dm` по `traceid` сразу по всем трём архивам. Регистр ID сохраняется. Пустые ID и маркеры пропусков `nan`, `null`, `unknown`, `unavailable`, `-` игнорируются при подсчёте узлов. Знаменатель — все непустые валидные traceid в прочитанных записях, даже если у них отсутствуют оба ID. Обрезать графы по 99-му процентилю для этой метрики не нужно.

Ускорение для агента. Считайте CSV в бинарном режиме, разделяйте строку максимум на 7 частей и работайте с bytes. Проверяйте заголовок каждого файла. Пропущенные строки и значения посчитайте и отразите в логе. Учитывайте, что графы на границах выборки могут быть неполными.
