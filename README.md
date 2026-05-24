# Aletheia Benchmark

Воспроизводимый бенчмарк для сравнения **Aletheia** (слой проверки фактов и многошагового рассуждения поверх языковой модели) с сырыми фронтир-моделями на публичных наборах SimpleQA и Bamboogle.

Полный отчёт с результатами и графиками: [REPORT.md](REPORT.md).

## Доступ к Aletheia

Aletheia сейчас закрытая, движок дорабатывается. Чтобы получить API-эндпоинт для тестов, напишите на **kirill@spell-book.net**.

## Быстрый старт

```bash
pip install -r requirements.txt

# 1) данные (публичные наборы)
python prepare_data.py --dataset simpleqa  --out simpleqa.jsonl  --n 300
python prepare_data.py --dataset bamboogle --out bamboogle.jsonl

# 2) конфиг: впишите выданный URL Aletheia и свои ключи
cp config.example.yaml config.yaml

# 3) прогон
python run_bench.py --mode qa --config config.yaml --data bamboogle.jsonl --workers 8
python run_bench.py --mode qa --config config.yaml --data simpleqa.jsonl  --workers 8
```

Артефакты прогона в `results/<timestamp>/`: построчный `per_item.jsonl`, агрегаты `summary.json` (ключи редактируются), таблица с попарными сравнениями (доверительные интервалы и McNemar).

## Структура

```
REPORT.md            полный отчёт с результатами
README.md            этот файл
requirements.txt     зависимости
config.example.yaml  шаблон конфига (без секретов)
prepare_data.py      выгрузка публичных наборов в jsonl
run_bench.py         оркестратор прогона и метрики
systems.py           адаптеры систем (Aletheia через API, сырые модели)
stats.py             доверительные интервалы, парный bootstrap, McNemar
figures/             графики из отчёта
```

## Метрики

Каждый ответ судья относит к одной из категорий: правильно, выдумка (уверенный неверный ответ), отказ (честное непредоставление ответа). Ключевые метрики: доля правильных ответов и доля выдумок (hallucination rate). Сравнения систем приводятся с доверительными интервалами (bootstrap) и тестом McNemar на парных исходах.

## Безопасность

Не храните реальные API-ключи в репозитории. Используйте переменные окружения или локальный `config.yaml`, исключённый из git.
