# Итоговая работа - воспроизведение результата SoCC ’21

Локальный Qwen3.5‑9B подготовил рецепт, исправил ранее сгенерированный скрипт по замечаниям, запустил эксперимент и написал `REPORT.md`. Успешный запуск зафиксирован в `text_tasks/alibaba-call-graphs-qwen/train.log`. В `agent.log` записаны действия модели, хеши записанных файлов и обратная связь к отчёту.

## Повторить расчёт

Нужен Python 3.9+. Скачайте три архива по инструкции в [data/README.md](text_tasks/alibaba-call-graphs-qwen/data/README.md) и сверьте их SHA‑256 с `data/manifest.tsv`. Затем из корня архива:

```bash
cd text_tasks/alibaba-call-graphs-qwen
python3 code/experiment.py
```

Сохранённый запуск обработал все три архива за 59.780 с и вывел `COUNTS 15767 395339`, то есть 3.9882%. PDF стр. 4 (п. 3.1) описывает долю выше 10%. Скрипт загружает CSV одного архива в память целиком.

## Повторить сессию агента

Запустите локальный сервер LM Studio с моделью Qwen3.5‑9B и создайте свежую папку задачи с `paper.pdf`, `task.md`, `expected.json` и `data/`. В корне архива выполните:

```bash
python3 -m pip install --target .deps -r requirements.txt
PYTHONPATH=.deps python3 run_agent.py --task text_tasks/alibaba-fresh --repair-from prior/experiment.py
```

Путь `--task` указывает на свежую папку. `prior/experiment.py` - кандидат, который получила модель в успешной сессии вместе с указаниями по исправлению заголовка CSV и формата метрики. Без `--repair-from` агент пишет эксперимент с нуля. Лимиты - 15 шагов, 120 секунд на запуск Python и бюджет 600 секунд на сессию.
