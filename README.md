# llm-text-handler

На первом шаге пайплайн делает один вызов LLM на текст и возвращает краткое резюме, три ключевые мысли и короткий полезный ответ.

## Установка

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Впиши свой ключ OpenRouter в `LLM_API_KEY` в файле `.env`. Там же можно сменить модель и адрес OpenAI-совместимого API.

## Запуск

В `sample_inputs/` уже есть три демонстрационных текста. Для своих примеров положи в каталог по одному UTF-8 `.txt` файлу на текст. Если хочешь прогнать только свои примеры, замени файлы `demo_*.txt` или передай путь к отдельному каталогу.

```sh
python main.py
python main.py sample_inputs/demo_meeting.txt
python main.py sample_inputs --record api
```

Результат выводится в stdout как JSON-массив с именем файла и полями `summary`, `key_points` и `helpful_response`. Ошибки выводятся в stderr. Если при обработке возникла ошибка хотя бы в одном файле, команда возвращает код `1` и всё равно выводит результаты успешных файлов.

Если локальная Ollama уже запущена и модель `qwen3:4b` скачана, тот же CLI можно запустить с отключённым режимом рассуждения:

```sh
LLM_API_KEY=ollama LLM_BASE_URL=http://127.0.0.1:11434/v1 \
  LLM_MODEL=qwen3:4b LLM_REASONING_EFFORT=none python main.py
```

## Эксперименты

`PROMPT_VERSION` выбирает пару инструкций из `prompts.py`. Пока доступна только `v0` (по умолчанию). Это исходный промпт и текст без обёртки. Бейзлайн API уже сохранён в `results.json`, повторять его не требуется.

Для локальной проверки одного файла с записью результата запусти

```sh
LLM_API_KEY=ollama LLM_BASE_URL=http://127.0.0.1:11434/v1 \
  LLM_MODEL=qwen3:4b LLM_REASONING_EFFORT=none PROMPT_VERSION=v0 \
  python main.py --record local sample_inputs/demo_meeting.txt
```

Флаг `--record api` или `--record local` выбирает каталог отчёта. Адрес и модель задаются отдельно через `LLM_BASE_URL` и `LLM_MODEL`. Для записи в local разрешён только локальный адрес. Без флага отчёт не создаётся.

После каждого файла обновляется `experiments/<каталог>/<версия>_<время UTC>.json`. В `results` лежат успешные ответы, в `attempts` — статус, длительность, число вызовов клиента и доступные счётчики токенов. Автоповторы отключены. Температура и seed остаются на усмотрение провайдера. Git игнорирует только отладочные отчёты в `experiments/local/`. Перед коммитом отчётов из `experiments/api/` проверь ответы на наличие персональных данных и секретов.
