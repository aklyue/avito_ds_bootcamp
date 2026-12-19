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
- `src/price_extraction/transformer.py` — обёртка ранкера над BERT, загрузчики моделей,
  обучение и инференс с поддержкой CPU/GPU
- `src/price_extraction/inference.py` — общий инференс, компонентные вероятности, блендинг
  с весами по вертикалям и декодирование
- `src/price_extraction/train.py` — обучение LightGBM и rubert-tiny2, подбор веса и порогов
- `src/price_extraction/predict.py` — предсказания для test и запись `outputs/answer.csv`
- `src/price_extraction/evaluate.py` — проверка готового файла предсказаний по val
- `scripts/train_base_transformer.py` — обучение Conversational RuBERT (заморожены
  embeddings и нижние 8 слоёв, `max_length=112`, сортировка батчей по длине)
- `scripts/validate_submission.py` — строгая проверка формата `answer.csv`
- `tests/` — юнит-тесты парсера, метрик, пайплайна и синтетического примера
- `outputs/` — модель, веса моделей, вероятности и `answer.csv` (в git не попадают)

## Установка

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
```

Для GPU-сборки PyTorch (в `requirements.txt` указан `torch==2.14.1+cu130`) установи колесо
с индекса PyTorch:

```
pip install --no-deps --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130
```

На CPU можно поставить обычный `torch==2.15.0`. Если transformers при работе с GPU в
оффлайне пытается скачать hub-ядра, помогает переменная `USE_HUB_KERNELS=NO`.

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

## Как получить `answer.csv`

1. Положить `train.csv`, `val.csv`, `test.csv` в `data/`.
2. Скачать базовую модель Conversational RuBERT (`ru_conversational_cased_L-12_H-768_A-12_pt_v1`)
   и положить файлы (`config.json`, `pytorch_model.bin`, `vocab.txt`, `tokenizer_config.json`)
   в `models/ru_conversational_cased_L-12_H-768_A-12_pt_v1/`. Веса `rubert-tiny2` подтянутся
   из Hugging Face или локального кеша.
3. Обучить быстрые модели и трансформеры:
   ```
   python -m price_extraction.train
   python scripts/train_base_transformer.py
   ```
   Получатся `outputs/model.pkl`, `outputs/transformer.pt`, `outputs/transformer_base.pt`.
4. Подобрать веса ансамбля и пороги по вертикалям на `val.csv`:
   ```
   python scripts/tune_vertical_weights.py
   ```
   Скрипт обновит `outputs/model.pkl`, добавив `vertical_weights` и `thresholds`, и выведет
   Macro-F1 на val.
5. Сгенерировать сабмит и проверить формат:
   ```
   python -m price_extraction.predict --data data/test.csv --output outputs/answer.csv
   python scripts/validate_submission.py
   ```
   Для финального сабмита в соревновании дополнительно смешивались вероятности двух
   ансамблей (на train и на train+val) по формулам из раздела «Подход».

## Как проверялось качество

- Локальная валидация шла на `val.csv` (3621 диалог) по точной метрике соревнования:
  точное посимвольное совпадение текста цены, F1 по вертикали `2C / (P + T)`,
  итог — макро-среднее по четырём вертикалям.
- Веса блендинга и пороги подбирались на `val.csv` покомпонентно по вертикалям,
  затем проверялось, что доля предсказанных цен на `test.csv` попадает в эталонный
  коридор (Goods ~0.33, Transport ~0.525, Realty ~0.26, Services ~0.08).
- Формат `answer.csv` перед каждой отправкой проверялся скриптом
  `scripts/validate_submission.py`: 3349 строк, заголовок `chat_id,target_price`,
  нет пустых значений и дублей, поля с запятой в кавычках.
- Контрольный прогон `predict` + `evaluate` на val для базового ансамбля даёт Macro-F1
  ~0.89; на Stepik лучший подтверждённый результат — 0.848 (см. «Результаты»).

## Пример ошибки, которая повлияла на решение

- **Цена третьей стороны.** В части диалогов покупатель упоминает цену конкурента
  («нашёл за 900», «на другом сайте дешевле»), и модель сначала принимала её за его
  собственное предложение. Добавили признаки контекста третьих лиц и предыдущей реплики
  продавца, а в трансформер — окно из соседних сообщений; это заметно подняло качество
  на Services (val F1 вырос примерно с 0.70 до 0.80 у базовой модели).
- **Разрыв составных сумм.** «1 млн 50» или «1’850» разбирались как два отдельных числа
  (`1 млн` и `50`), из-за чего правильный спан не находился. Добавили компактный шаблон
  составных сумм, поддержку апострофа как разделителя разрядов и опечаток вроде «тиш»;
  покрытие эталонных спанов на train выросло примерно с 96% до 97%.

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

Веса и пороги базового ансамбля по вертикалям (base / tiny2 / LightGBM, threshold):

- Goods: 0.4 / 0.2 / 0.4, threshold 0.70
- Transport: 0.5 / 0.2 / 0.3, threshold 0.65
- Realty: 0.6 / 0.0 / 0.4, threshold 0.65
- Services: 0.7 / 0.3 / 0.0, threshold 0.71

Финальная версия собрана из двух тройных ансамблей: `p7` (модели, обученные на train) и
`p8` (LightGBM и rubert-tiny2 дообучены на train+val, Conversational RuBERT-base — тоже на
train+val с сохранением заморозки; отдельные чекпоинты `*_full`). Гибрид по вертикалям:

- Goods: 0.75 × p7 + 0.25 × p8, threshold 0.70
- Transport: p8, threshold 0.63
- Realty: 0.75 × p7 + 0.25 × p8, threshold 0.65
- Services: 0.5 × p7 + 0.5 × p8, threshold 0.70

Вероятности калибровались по долям предсказаний на test (Goods ~0.33, Transport ~0.525,
Realty ~0.26, Services ~0.08). Прогресс сабмитов на Stepik: 0.821 → 0.823 → 0.836 →
0.847 → 0.848 (лучший подтверждённый результат).

## Тесты

```
pytest
```
