# llm-text-handler

Утилита командной строки обрабатывает текст через OpenAI-совместимый API. Для каждого непустого файла она делает один запрос и возвращает резюме, три ключевые мысли и короткий ответ на языке исходного текста.

## Установка

Проект использует Python 3.12 и одно окружение для CLI и локальной модели. Выполни команды из корня проекта.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Загрузка локальной модели

[DocumentClassifier](classifier.py) загружает [Multilingual MiniLMv2 L6](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli) и токенизатор на CPU. Для первого запуска нужен доступ к Hugging Face. Файл `.env` и `LLM_API_KEY` не требуются.

```sh
HF_HUB_DISABLE_XET=1 python -c 'from classifier import DocumentClassifier; print(DocumentClassifier.load().revision)'
```

После скачивания можно загрузить модель из кеша без сети.

```sh
HF_HUB_OFFLINE=1 python -c 'from classifier import DocumentClassifier; print(DocumentClassifier.load().revision)'
```

В приложении вызови `DocumentClassifier.load()` один раз до обхода файлов и используй полученный экземпляр для всех документов. Импорт `classifier` не загружает модель. Пока доступна только загрузка. В [журнале экспериментов](experiments/classification/experiments.md) приведены замеры времени и памяти.

## Настройка CLI для генерации

Создай файл настроек. Если `.env` уже существует, команда сохранит его содержимое.

```sh
cp -n .env.example .env
```

Для OpenRouter укажи ключ в `LLM_API_KEY` в файле `.env`. Адрес API и модель задаются через `LLM_BASE_URL` и `LLM_MODEL`. Не отправляй во внешний API файлы с секретами или персональными данными.

В [.env.example](.env.example) выбран **`PROMPT_VERSION=v2`**. V2 получил лучшие суммарные оценки за два прогона на Nemotron и лучший результат на четырёх новых текстах. [Сравнение и ограничения](experiments/experiments.md#итог-этапа-2) приведены в журнале. Доступные версии перечислены в [prompts.py](prompts.py). Если переменная нигде не задана, CLI использует `v0`.

## Запуск

```sh
python main.py sample_inputs/demo_meeting.txt
python main.py sample_inputs
```

Без аргументов `python main.py` обработает все файлы `*.txt` из `sample_inputs/`. Сейчас там 20 примеров, поэтому полный запуск потребует 20 запросов к модели. Для своих текстов передай путь к файлу или каталогу. В каталоге утилита читает только `*.txt` в UTF-8 без обхода подкаталогов. Чтобы пропустить один файл, добавь `--skip demo_meeting.txt`.

Для локального запуска с работающей Ollama и загруженной моделью `qwen3:4b` выполни

```sh
LLM_API_KEY=ollama LLM_BASE_URL=http://127.0.0.1:11434/v1 \
  LLM_MODEL=qwen3:4b LLM_REASONING_EFFORT=none \
  python main.py sample_inputs/demo_meeting.txt
```

## Результат

В стандартный вывод попадает JSON-массив. Каждый успешно обработанный файл представлен одним объектом.

| Поле | Содержимое | Ограничение в промпте V2 |
| --- | --- | --- |
| `file` | Имя исходного файла, добавленное программой | — |
| `summary` | Суть ситуации и цель автора | До 40 слов |
| `key_points` | Три ключевые детали | До 20 слов на пункт |
| `helpful_response` | Ответ, совет или черновик сообщения | До 60 слов |

Pydantic проверяет структуру ответа модели, непустые строки и ровно три пункта. Ограничения по словам и различие пунктов заданы в промпте. Перед отправкой черновика проверь факты и обещания. У программы нет доступа к почте или заявкам.

Логи и ошибки идут в stderr. При ошибке обработки хотя бы одного файла команда возвращает код `1` и выводит все успешные результаты.

## Сохранение отчёта

```sh
python main.py --record api sample_inputs/demo_meeting.txt
```

Флаг `--record api` сохраняет отчёт в `experiments/api/`, а `--record local` — в `experiments/local/` и требует локального адреса. Флаг выбирает каталог отчёта. Подключение определяют `LLM_BASE_URL` и `LLM_MODEL`. Без `--record` отчёт не создаётся.

Каждый запуск с записью создаёт файл `<версия>_<время UTC>.json` и обновляет его после каждого входа. В `results` находятся успешные ответы, в `attempts` — статус, время, число вызовов и доступные метаданные модели и токенов. Автоповторы отключены. Git игнорирует `experiments/local/`. Перед публикацией проверь содержимое отчётов из `experiments/api/`.
