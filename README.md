# Авито: вытаскиваем цену покупателя из переписки

Задача — по диалогу из чата понять максимальную цену, которую покупатель готов отдать:
прямое предложение, названный бюджет или сумму, которую он считает для себя приемлемой.
Если подходящей цены в диалоге нет, ответ — `NONE`.

## Структура

- `data/train.csv`, `data/val.csv`, `data/test.csv` — исходные данные
- `src/price_extraction/parsing.py` — поиск кандидатов-цен: числа с разрядами и дробной
  частью, приставки (тыс/к/млн/т.р. и т.п.), валюты, составные суммы вида «1 млн 300»
- `src/price_extraction/features.py` — признаки кандидата: размер, единицы, окружение,
  позиция в диалоге, сопоставление с ценами продавца и другими кандидатами
- `src/price_extraction/data.py` — чтение CSV и извлечение кандидатов из сообщений покупателя
- `src/price_extraction/metrics.py` — F1 по вертикалям и макро-F1 по правилам соревнования
- `src/price_extraction/train.py` — обучение HistGradientBoosting, подбор порога по val
- `src/price_extraction/predict.py` — предсказания для test и запись `outputs/answer.csv`
- `src/price_extraction/evaluate.py` — проверка готового файла предсказаний по val
- `tests/` — юнит-тесты парсера, метрик и пайплайна признаков
- `outputs/` — модель и `answer.csv`

## Установка

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
```

На Linux/macOS активация: `source .venv/bin/activate`.

## Запуск

```
python -m price_extraction.train
python -m price_extraction.predict
python -m price_extraction.evaluate --pred outputs/answer.csv
```

После установки пакета доступны консольные команды `avito-train`, `avito-predict`,
`avito-evaluate`.

## Подход

1. Из реплик покупателя достаём все числовые упоминания, сохраняя исходный текст спана.
2. Для каждого кандидата считаем признаки и классифицируем: является ли он искомой ценой.
3. Берём кандидата с максимальной вероятностью; если она ниже порога — возвращаем `NONE`.
4. Порог подбираем на `val` по макро-F1, чтобы не плодить лишние цены.
