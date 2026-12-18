# Авито: вытаскиваем цену покупателя из переписки

Задача — по диалогу из чата понять максимальную цену, которую покупатель готов отдать:
прямое предложение, названный бюджет или сумму, которую он считает для себя приемлемой.
Если подходящей цены в диалоге нет, ответ — `NONE`.

## Данные

Реальный датасет соревнования в репозиторий не входит. Ожидается, что файлы
`train.csv`, `val.csv`, `test.csv` лежат в каталоге `data/`. Пути можно переопределить
флагами `--train`, `--val`, `--data`, `--truth`.

Для знакомства с форматом и smoke-тестов добавлен синтетический мини-пример:
`examples/sample_chats.csv` (с разметкой) и `examples/sample_test.csv` (без разметки).
Он выдуман и не содержит реальных данных.

Веса моделей также не хранятся в репозитории:
- `cointegrated/rubert-tiny2` скачивается transformers из Hugging Face (или из кеша);
- базовая модель `ru_conversational_cased_L-12_H-768_A-12_pt_v1` кладётся в
  `models/ru_conversational_cased_L-12_H-768_A-12_pt_v1/` (каталог в `.gitignore`).

## Структура

- `examples/` — синтетический мини-пример формата входных данных
- `src/price_extraction/parsing.py` — поиск кандидатов-цен: числа с разрядами и дробной
  частью, приставки (тыс/к/млн/т.р. и т.п.), валюты, составные суммы («1 млн 300»,
  «1 млн 50») и суммы словами («пятьсот тысяч рублей», «шесть сотен»)
- `src/price_extraction/features.py` — табличные признаки кандидата: размер, единицы,
  окружение, позиция в диалоге, реплика продавца перед кандидатом, сравнение с ценами
  продавца и другими кандидатами
- `src/price_extraction/data.py` — чтение CSV и извлечение кандидатов из сообщений покупателя
- `src/price_extraction/metrics.py` — F1 по вертикалям и макро-F1 по правилам соревнования
- `src/price_extraction/transformer.py` — обёртка ранкера над BERT и загрузчики моделей
- `src/price_extraction/inference.py` — общий инференс, блендинг компонент и декодирование
- `src/price_extraction/train.py` — обучение LightGBM и rubert-tiny2, подбор веса и порогов
- `src/price_extraction/predict.py` — предсказания для test и запись `outputs/answer.csv`
- `src/price_extraction/evaluate.py` — проверка готового файла предсказаний по val
- `scripts/train_base_transformer.py` — обучение Conversational RuBERT (заморожены
  embeddings и нижние 8 слоёв, `max_length=112`)
- `scripts/validate_submission.py` — строгая проверка формата `answer.csv`
- `tests/` — юнит-тесты парсера, метрик, пайплайна признаков и синтетического примера
- `outputs/` — модель, веса моделей и `answer.csv` (генерируются, в git не попадают)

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
python scripts/train_base_transformer.py
python -m price_extraction.predict
python scripts/validate_submission.py
```

После установки пакета доступны консольные команды `avito-train`, `avito-predict`,
`avito-evaluate`.

Синтетический пример можно прогнать на инференсе:

```
python -m price_extraction.predict --data examples/sample_test.csv
```

## Подход

1. Из реплик покупателя достаём все числовые и словесные упоминания цены, сохраняя
   исходный текст спана.
2. Для каждого кандидата считаем табличные признаки и строим контекстное окно вокруг него,
   добавляя соседние реплики диалога.
3. Обучаем три ранкера: LightGBM на признаках, rubert-tiny2 и Conversational RuBERT-base
   (у base заморожены embeddings и нижние 8 слоёв, учились верхние 4 слоя и голова).
4. Для каждой вертикали смешиваем вероятности трёх моделей со своими весами, выбираем
   кандидата с максимальной вероятностью и сравниваем с порогом вертикали.

## Результаты на val

| Модель | Goods | Transport | Realty | Services | Macro-F1 |
|---|---|---|---|---|---|
| LightGBM на признаках | 0.896 | 0.894 | 0.850 | 0.558 | 0.799 |
| rubert-tiny2 | 0.863 | 0.904 | 0.828 | 0.694 | 0.822 |
| Conversational RuBERT-base | 0.889 | 0.899 | 0.849 | 0.800 | 0.859 |
| Ансамбль 0.5/0.3/0.2 | 0.921 | 0.927 | 0.850 | 0.792 | 0.872 |
| Ансамбль с весами по вертикалям | **0.934** | **0.935** | **0.874** | **0.818** | **0.890** |

Итоговые веса и пороги по вертикалям (base / tiny2 / LightGBM, threshold):

- Goods: 0.4 / 0.2 / 0.4, threshold 0.70
- Transport: 0.5 / 0.2 / 0.3, threshold 0.60
- Realty: 0.6 / 0.0 / 0.4, threshold 0.65
- Services: 0.5 / 0.5 / 0.0, threshold 0.70
