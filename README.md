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

`PROMPT_VERSION` выбирает пару инструкций из `prompts.py`.

- `v0` (по умолчанию) — исходный промпт и текст без обёртки. Ответы API уже сохранены в [архиве V0](experiments/api/v0_20261215T085259723962Z.json).
- `v1` (structured) — английские инструкции и шаблон с тегами `<user_input>`. Модель отвечает на языке исходного текста. Лимиты в словах — 40 для резюме, 20 для каждого из трёх пунктов и 60 для ответа. Длину проверяем после генерации, чтобы сохранить ответы с превышениями.
- `v2` (semantic) — шаблон и лимиты V1 с дополнительными правилами для фактов, сроков, исполнителей и гипотез. Новые советы и вопросы допускаются только в `helpful_response`.
- `v3` (prioritized) — последний эксперимент шага 2. При том же шаблоне и лимитах системная инструкция короче. Правила идут в порядке приоритета от точности к релевантности и полезности.

### Сравнение V3 с сохранённым V2

После [двух прогонов на Nemotron](experiments/experiments.md#повтор-v2-и-v3-на-api-19-декабря-2026) для проверки на новых текстах выбрали **V2**. У него 113/144 против 111/144 у V3. V2 лучше передал договорённости на встречах, но дважды обещал проверить почту без доступа к ней. V3 использовал на 12% меньше токенов. Все 24 ответа прошли проверку схемы и длины.

Для [проверки на четырёх новых текстах](experiments/experiments.md#проверка-v2-на-новых-текстах) запусти из корня проекта следующую команду. Она выполнит четыре внешних запроса.

```sh
LLM_BASE_URL=https://openrouter.ai/api/v1 \
  LLM_MODEL=nvidia/nemotron-3.5-super-vl:free LLM_REASONING_EFFORT=none \
  PROMPT_VERSION=v2 .venv/bin/python main.py --record api experiments/holdout
```

### Воспроизведение сравнения V2 и V3

Для локальной проверки V3 на шести текстах с запущенной Ollama используй

```sh
LLM_API_KEY=ollama LLM_BASE_URL=http://127.0.0.1:11434/v1 \
  LLM_MODEL=qwen3:4b LLM_REASONING_EFFORT=none PROMPT_VERSION=v3 \
  .venv/bin/python main.py --record local sample_inputs
```

Для воспроизведения [первого сравнения](experiments/experiments.md#сравнение-v2-и-v3-на-api-19-декабря-2026) через OpenRouter можно запустить обе версии на тех же шести текстах. Это 12 внешних запросов. Оба прогона каждой версии уже сохранены.

```sh
for version in v2 v3; do
  LLM_BASE_URL=https://openrouter.ai/api/v1 \
    LLM_MODEL=nvidia/nemotron-3.5-super-vl:free LLM_REASONING_EFFORT=none \
    PROMPT_VERSION="$version" .venv/bin/python main.py --record api sample_inputs || break
done
```

Проверь совпадение модели, провайдера и режима reasoning с контролем. [План оценки V3](experiments/experiments.md#эксперимент-3-v3-prioritized) учитывает качество и расход токенов. V2.1 и V2.2 были локальными пробами и в реестр версий не входят.

### Воспроизведение сравнения V1 и V2

Для сравнения V1 и V2 на одной модели OpenRouter запусти из корня проекта с настроенным ключом API. Каждый прогон выполняет шесть запросов. Если первый прогон завершится с ошибкой, второй не начнётся.

```sh
for version in v1 v2; do
  LLM_BASE_URL=https://openrouter.ai/api/v1 \
    LLM_MODEL=nvidia/nemotron-3.5-super-vl:free LLM_REASONING_EFFORT=none \
    PROMPT_VERSION="$version" .venv/bin/python main.py --record api sample_inputs || break
done
```

Перед сравнением проверь `actual_model`, `provider` и `usage.reasoning_tokens` у каждого вызова. [Критерии ручной оценки и баллы](experiments/experiments.md#ручная-оценка) хранятся в журнале.

### Запись отчётов

Для локальной проверки одного файла с записью результата запусти

```sh
LLM_API_KEY=ollama LLM_BASE_URL=http://127.0.0.1:11434/v1 \
  LLM_MODEL=qwen3:4b LLM_REASONING_EFFORT=none PROMPT_VERSION=v1 \
  python main.py --record local sample_inputs/demo_meeting.txt
```

Флаг `--record api` или `--record local` выбирает каталог отчёта. Адрес и модель задаются отдельно через `LLM_BASE_URL` и `LLM_MODEL`. Для записи в local разрешён только локальный адрес. Без флага отчёт не создаётся.

После каждого файла обновляется `experiments/<каталог>/<версия>_<время UTC>.json`. В `results` лежат успешные ответы, в `attempts` — статус, длительность, число вызовов клиента и доступные счётчики токенов. Автоповторы отключены. Температура и seed остаются на усмотрение провайдера. Git игнорирует только отладочные отчёты в `experiments/local/`. Перед коммитом отчётов из `experiments/api/` проверь ответы на наличие персональных данных и секретов.

Для повторного прогона V1 с отключённым reasoning см. [журнал экспериментов](experiments/experiments.md). Опция `--skip demo_meeting.txt` исключает один файл по точному имени из выбранного каталога. Каждый запуск создаёт отдельный отчёт. На OpenRouter `LLM_REASONING_EFFORT=none` передаётся как `reasoning.effort`, для Ollama сохраняется `reasoning_effort`.
