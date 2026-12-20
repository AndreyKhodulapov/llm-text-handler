# Локальная классификация документов

## Загрузка MiniLM · 20 декабря 2026

Замерил время загрузки модели и токенизатора до обработки документов. Входные тексты и [ручная разметка](expected.json) в замерах не участвовали.

| Параметр | Значение |
| --- | --- |
| Модель | [MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli/tree/0a71e92a985b6e1ad1828cf67ce9c459639c1dca) |
| Ревизия модели и токенизатора | `0a71e92a985b6e1ad1828cf67ce9c459639c1dca` |
| Платформа | macOS 26.0.1, x86_64, Python 3.12.9 |
| Библиотеки | PyTorch 2.2.2, Transformers 4.57.6, NumPy 1.26.4 |
| Загрузка | huggingface-hub 0.36.2, safetensors 0.8.0, tokenizers 0.22.2 |
| Модель в памяти | `XLMRobertaForSequenceClassification`, CPU, `eval()` |
| Токенизатор | `XLMRobertaTokenizerFast`, заявленный предел 512 токенов |
| Метки из `model.config.id2label` | 0 — `entailment`, 1 — `neutral`, 2 — `contradiction` |
| Размер файлов в кеше | 429,30 МиБ, из них 408,17 МиБ занимает `model.safetensors` |

### Результаты загрузки

| Запуск | Время `load()` | Пиковая память процесса (RSS) |
| --- | ---: | ---: |
| Первое скачивание и загрузка, `HF_HUB_DISABLE_XET=1` | 118,84 с | 783,24 МиБ |
| Загрузка из кеша без сети, `HF_HUB_OFFLINE=1` | 6,01 с | 736,89 МиБ |

Каждый режим запускался один раз в отдельном процессе без `LLM_API_KEY`. Время включает импорт Transformers и PyTorch внутри `load()`. Первый запуск зависит от скорости сети. Пиковая RSS учитывает весь процесс Python, включая библиотеки. При обработке документов расход памяти может измениться.

### Как повторить замер на macOS

В активированном окружении из [инструкции по установке](../../README.md#установка) выполни команду из корня проекта. Для замера первого скачивания замени `HF_HUB_OFFLINE=1` на `HF_HUB_DISABLE_XET=1` и укажи пустой каталог в `HF_HUB_CACHE`. При повторном запуске используй тот же каталог.

```sh
env -u LLM_API_KEY HF_HUB_OFFLINE=1 python -c '
import resource
from time import perf_counter
from classifier import DocumentClassifier

start = perf_counter()
classifier = DocumentClassifier.load()
print("load_s", perf_counter() - start)
print("peak_rss_mib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
print("revision", classifier.revision)
print("labels", classifier.model.config.id2label)
'
```

## Классификация на 20 документах · 20 декабря 2026

**Для автоматической маршрутизации пока рано выбирать модель.** Лучший вариант MiniLM по категории (E2) дал 7 верных ответов из 20. Обе метки совпали только у трёх документов о встречах и объявления `one_fact.txt`. Специализированная модель тональности улучшила macro F1, но при тех же категориях E2 число полных совпадений осталось прежним.

### Результаты

| Прогон и оценки по файлам | Категория, accuracy | Macro F1 | Тональность, accuracy | Macro F1 | Обе метки |
| --- | ---: | ---: | ---: | ---: | ---: |
| [E1 · короткие гипотезы](e1.json) | 5/20 (25%) | 0,178 | 4/20 (20%) | 0,262 | 0/20 (0%) |
| [E2 · подробные описания](e2.json) | 7/20 (35%) | 0,272 | 11/20 (55%) | 0,237 | 4/20 (20%) |
| [E3 · русские гипотезы](e3.json) | 4/20 (20%) | 0,190 | 8/20 (40%) | 0,330 | 0/20 (0%) |
| [E4 · RuBERT для тональности](e4.json) + категории E2 | 7/20 (35%) | 0,272 | 12/20 (60%) | 0,364 | 4/20 (20%) |
| Всегда `support` и `neutral` | 5/20 (25%) | 0,057 | 15/20 (75%) | 0,286 | 5/20 (25%) |

Последняя строка показывает эффект дисбаланса на этой выборке. Все пять документов поддержки размечены как нейтральные. Accuracy — доля верных меток, macro F1 — среднее F1 по всем семи категориям или трём тональностям с равным весом каждого класса. Для класса без предсказаний F1 равен нулю. Полное совпадение требует обеих правильных меток на одном документе.

### Условия и гипотезы

Основа — коммит `f7a4553`, все 20 файлов из [sample_inputs](../../sample_inputs/) и [исходная разметка](expected.json). Каждому классификатору передавали только текст. Имена файлов использовали для сопоставления с эталоном после инференса. Это выборка для настройки. Семь документов для итоговой оценки в прогоны не входили.

E1–E3 использовали MiniLM ревизии `0a71e92a985b6e1ad1828cf67ce9c459639c1dca` из раздела о загрузке и [DocumentClassifier.classify](../../classifier.py). В E1 взяты гипотезы из коммита. В E2 и E3 менялись только словари гипотез в памяти процесса. На документ приходился один батч из десяти пар. По логитам `entailment` вычисляли отдельный softmax для каждой группы и выбирали максимум. Класс `other` участвовал наравне с остальными, для нейтрального тона была отдельная гипотеза. В E3 изменились и язык, и содержание гипотез, поэтому отдельно измерить эффект языка по этому сравнению нельзя.

| Метка | E1 | E2 | E3 |
| --- | --- | --- | --- |
| `meeting` | This text is about a meeting. | This document describes a meeting, the decisions made or the action items agreed upon by the participants. | Участники встречи договорились о дальнейших действиях. |
| `support` | This text is a support request. | The author reports a technical problem or needs help with access or the status of a request. | Нужна помощь, чтобы разобраться со сбоем или проверить статус заявки. |
| `feedback` | This text is feedback. | The author shares their experience with a product or service and evaluates it or suggests an improvement. | Пользователь делится впечатлениями от продукта и даёт ему оценку. |
| `complaint` | This text is a complaint. | The author complains about poor service, a broken promise or a failure to deliver what they paid for. | Клиент недоволен качеством обслуживания и предъявляет претензию компании. |
| `sales` | This text is a sales inquiry. | The author is considering a purchase and asks about products, pricing plans or terms of sale. | Покупатель выбирает подходящий вариант и хочет узнать условия покупки. |
| `general_question` | This text is a general question. | The author asks for an explanation of a general topic or advice on a personal matter. | Человек хочет лучше понять тему и просит совета или объяснения. |
| `other` | This text is about another topic. | This is an announcement or a writing task unrelated to the other topics. | Это обычное информационное сообщение или просьба составить текст. |
| `positive` | The author's sentiment is positive. | The author expresses satisfaction, gratitude or enthusiasm about their experience. | Автор доволен результатом и хвалит работу. |
| `neutral` | The author's sentiment is neutral. | The author describes a situation or asks a question in a matter-of-fact tone without expressing a strong opinion. | Автор спокойно излагает факты или задаёт вопрос. |
| `negative` | The author's sentiment is negative. | The author expresses dissatisfaction, frustration or disappointment with their experience. | Автор недоволен и выражает разочарование. |

Для E4 взяли [cointegrated/rubert-tiny-sentiment-balanced](https://huggingface.co/cointegrated/rubert-tiny-sentiment-balanced/tree/e0679dd4460e48648f5d4d819ae0f505384f5a9d), ревизия `e0679dd4460e48648f5d4d819ae0f505384f5a9d`. Это [классификатор коротких русскоязычных текстов](https://huggingface.co/cointegrated/rubert-tiny-sentiment-balanced). Для каждого документа считали softmax по трём логитам модели и брали максимум по `id2label`. В примере автора применяется sigmoid. Выбор максимума совпадает, численные оценки отличаются. В E4 категории не пересчитывали. Для совместной метрики объединили по имени файла тональность E4 и категорию E2, у которой был лучший macro F1.

### Разбор ошибок

- **Категории.** E1 принял все три претензии за обращения в поддержку, а три из пяти обращений в поддержку — за претензии. E2 верно нашёл все встречи и оба запроса о покупке, но назначил `meeting` всем пяти обращениям в поддержку. Из трёх отзывов только `feedback_mixed.txt` попал в `feedback`, два других отнесены к `sales`. В E3 три запроса поддержки попали в `feedback`. Ни один вариант не распознал ни одной претензии или общего вопроса.
- **Язык.** Для `english_request.txt` с запросом о статусе пропуска E1 → E2 → E3 дали `other` → `meeting` → `feedback`. Для `mixed_language.txt` с техническим инцидентом получили `complaint` → `meeting` → `meeting`. Оба эталона — `support / neutral`. Тональность обоих верно определили E2 и E4.
- **Редкие тональности.** E1 ни разу не выбрал `neutral`. E2 пропустил все четыре негативных и единственный позитивный пример. E3 распознал позитивный отзыв и одну претензию, при этом ошибся на 9 из 15 нейтральных текстов. E4 распознал 11 из 15 нейтральных и один из четырёх негативных (`complaint_emotional.txt`). Официальную претензию и `multiple_intents.txt` он счёл нейтральными, смешанный отзыв — позитивным, единственный позитивный — нейтральным. Одного позитивного примера мало для вывода об устойчивости.
- **Правило для `other`.** После разбора ошибок проверили на сохранённых оценках условие, при котором `other` должен опережать лучшую из шести остальных категорий хотя бы на 0,05. Иначе выбирается лучшая из шести. В E2 у `one_fact.txt` отрыв 0,138, у ошибочного `complaint_refund.txt` — 0,039. Второй документ перешёл из `other` в `sales`, правильная категория осталась `complaint`. У E2 сохранились 7/20, macro F1 вырос до 0,290. E1 потерял верное объявление и снизился до 4/20 (0,112), E3 остался на 4/20 (0,190). Задание на подготовку памятки `demo_unclear_request.txt` пропустили все варианты. Порог не вводим.

### Время и память

| Вариант | Загрузка из кеша, с | Пик RSS при загрузке, МиБ | Обработка 20 текстов, с | Медиана, мс/текст | Пик RSS процесса, МиБ | Макс. токенов |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 5,76 | 748,84 | 5,338 | 313 | 1032,48 | 221 |
| E2 | 4,84 | 744,02 | 5,733 | 297 | 1068,59 | 238 |
| E3 | 4,89 | 747,27 | 5,398 | 325 | 1051,64 | 228 |
| E4, только тональность | 3,79 | 260,32 | 0,271 | 14 | 294,65 | 262 |

Окружение совпадает с замером загрузки выше. CPU, 4 потока PyTorch, `HF_HUB_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, без `LLM_API_KEY`. Каждый вариант запускался один раз в отдельном процессе, по одному документу в алфавитном порядке имён файлов, без прогрева. Время обработки — сумма замеров от токенизации до получения меток и оценок, без чтения файлов, загрузки модели и подсчёта метрик. Пиковая RSS включает библиотеки и модель. Совместное потребление памяти E2 и E4 не измеряли. Длины до усечения считали отдельно, для MiniLM — по парам с гипотезами. Все входы уложились в 512 токенов.

В матрицах строки соответствуют эталону, столбцы — предсказаниям. Значения указаны в документах. Для E4 используется матрица категорий E2.

### Матрицы ошибок по категории

| Вариант | Эталон | meeting | support | feedback | complaint | sales | general_question | other |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | meeting | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| E1 | support | 0 | 1 | 0 | 3 | 0 | 0 | 1 |
| E1 | feedback | 1 | 1 | 0 | 0 | 0 | 0 | 1 |
| E1 | complaint | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| E1 | sales | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| E1 | general_question | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| E1 | other | 0 | 0 | 1 | 0 | 0 | 0 | 1 |
| E2 | meeting | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| E2 | support | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| E2 | feedback | 0 | 0 | 1 | 0 | 2 | 0 | 0 |
| E2 | complaint | 1 | 0 | 0 | 0 | 1 | 0 | 1 |
| E2 | sales | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| E2 | general_question | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| E2 | other | 1 | 0 | 0 | 0 | 0 | 0 | 1 |
| E3 | meeting | 1 | 0 | 2 | 0 | 0 | 0 | 0 |
| E3 | support | 1 | 1 | 3 | 0 | 0 | 0 | 0 |
| E3 | feedback | 0 | 2 | 1 | 0 | 0 | 0 | 0 |
| E3 | complaint | 0 | 2 | 1 | 0 | 0 | 0 | 0 |
| E3 | sales | 1 | 0 | 0 | 0 | 1 | 0 | 0 |
| E3 | general_question | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| E3 | other | 0 | 1 | 1 | 0 | 0 | 0 | 0 |

### Матрицы ошибок по тональности

| Вариант | Эталон | positive | neutral | negative |
| --- | --- | ---: | ---: | ---: |
| E1 | positive | 1 | 0 | 0 |
| E1 | neutral | 1 | 0 | 14 |
| E1 | negative | 1 | 0 | 3 |
| E2 | positive | 0 | 1 | 0 |
| E2 | neutral | 2 | 11 | 2 |
| E2 | negative | 0 | 4 | 0 |
| E3 | positive | 1 | 0 | 0 |
| E3 | neutral | 5 | 6 | 4 |
| E3 | negative | 2 | 1 | 1 |
| E4 | positive | 0 | 1 | 0 |
| E4 | neutral | 3 | 11 | 1 |
| E4 | negative | 1 | 2 | 1 |
