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
