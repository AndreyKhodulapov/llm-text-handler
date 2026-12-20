"""Шаги 4.5 и 4.6. Предпросмотр повтора: python -m experiments.routing.api --local-settings"""
import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from time import perf_counter

from dotenv import dotenv_values
from openai import APIError, APIStatusError

from llm_client import GenerationSettings, LLMClient
from schemas import ClassificationResult

from .few_shot import EXAMPLES, LOCAL, example_block
from .run import ROOT, SETTINGS, prepare_cases, validate_answer

MODEL = "nvidia/nemotron-3.5-super-vl:free"
BASE_URL = "https://openrouter.ai/api/v1"
REPORT = LOCAL / "routing_api_45.json"
LOCAL_SETTINGS_REPORT = LOCAL / "routing_api_46.json"
LOCAL_GENERATION: GenerationSettings = {
    "temperature": SETTINGS["options"]["temperature"],
    "seed": SETTINGS["options"]["seed"],
    "max_tokens": SETTINGS["options"]["num_predict"],
    "stream": SETTINGS["stream"],
}
PROMPT_SHA256 = "2c04e5be9e0cfe9f288bb11b4d9fd6d8c1681d497002b31e2d447e1e21e23720"
EXAMPLE_BY_ROUTE = {("meeting", "neutral"): "meeting", ("support", "neutral"): "support"}
DAILY_LIMIT = 50
RESERVE = 10


def prepare_jobs():
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    jobs = []
    for name, prepared, _ in prepare_cases():
        labels = prepared.classification
        key = EXAMPLE_BY_ROUTE.get((labels.category, labels.sentiment))
        system = prepared.system_prompt
        if key:
            system += example_block(examples[key])
        jobs.append({
            "file": name, "classification": labels.model_dump(), "example": key,
            "system_prompt": system, "user_prompt": prepared.user_prompt,
        })

    rows = [[j["file"], j["system_prompt"], j["user_prompt"]] for j in jobs]
    encoded = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != PROMPT_SHA256:
        raise ValueError("Сообщения или порядок файлов отличаются от шага 4.4.")
    return jobs


def load_report(jobs, path, generation):
    settings = {"version": "v2_routed", "model": MODEL, "reasoning_effort": "none",
                "prompt_sha256": PROMPT_SHA256}
    if not path.exists():
        if generation is not None:
            settings["generation"] = generation
        return {**settings, "attempts": []}
    report = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(report, dict) or report.get("generation") != generation
            or any(report.get(k) != v for k, v in settings.items())):
        raise ValueError("Настройки сохранённого прогона отличаются.")
    attempts = report.get("attempts")
    if not isinstance(attempts, list) or len(attempts) > len(jobs):
        raise ValueError("Повреждён список попыток.")
    for attempt, job in zip(attempts, jobs):
        if not isinstance(attempt, dict) or any(attempt.get(k) != v for k, v in job.items()):
            raise ValueError(f"Отчёт не совпадает с заданием {job['file']}.")
    return report


def save(report, path):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def recorded_today(attempts):
    today = datetime.now(UTC).date()
    return sum(a["calls"] for a in attempts
               if datetime.fromisoformat(a["started_at"]).astimezone(UTC).date() == today)


def batch_size(done, spent_today, limit, *, single_first=True):
    # Расход включает все предыдущие попытки за сегодня, в том числе таймауты.
    available = DAILY_LIMIT - RESERVE - spent_today
    for target in (10, 6):
        if done < target and target - done <= available:
            # Первый ответ проверяем отдельно до отправки остальных документов.
            return 1 if single_first and not done else min(target - done, limit)
    return 0


def send_one(client, job, report, path):
    attempt = {**job, "started_at": datetime.now(UTC).isoformat(), "status": "pending",
               "calls": 1}
    # При прерывании процесса эта попытка уже занята и не будет отправлена повторно.
    report["attempts"].append(attempt)
    save(report, path)
    start = perf_counter()
    try:
        content = client.complete(job["system_prompt"], job["user_prompt"])
        attempt["response"] = content
        if client.metadata.get("actual_model") != MODEL:
            raise ValueError("OpenRouter вернул другую модель.")
        if client.metadata.get("finish_reason") != "stop":
            raise ValueError("Генерация не завершилась штатно.")
        labels = ClassificationResult.model_validate(job["classification"])
        attempt.update(validate_answer(content, labels))
        if attempt.get("within_limits") is False:
            attempt["error"] = "Превышены лимиты слов 40/20/60."
    except APIStatusError as exc:
        attempt["error"] = f"OpenRouter HTTP {exc.status_code} ({exc.code or type(exc).__name__})"
    except (APIError, OSError) as exc:
        attempt["error"] = type(exc).__name__
    except ValueError as exc:
        attempt["error"] = str(exc)
    finally:
        attempt.update(client.metadata, usage=client.usage, seconds=round(perf_counter() - start, 3))
        if "error" in attempt:
            attempt["status"] = "failed"
        elif "result" in attempt:
            attempt["status"] = "success"
        save(report, path)
    return attempt


def run(args, path):
    jobs = prepare_jobs()
    generation = LOCAL_GENERATION if args.local_settings else None
    report = load_report(jobs, path, generation)
    done = len(report["attempts"])
    spent = args.spent_today
    if args.local_settings:
        original = load_report(jobs, REPORT, None)
        known = recorded_today(original["attempts"] + report["attempts"])
        spent = max(known, spent or 0)
        print(f"Учтено попыток за сегодня (UTC) — {spent}, из них в отчётах 4.5 и 4.6 — {known}.")
    count = batch_size(done, spent or 0, args.limit, single_first=not args.local_settings)
    print(f"{MODEL} · v2_routed · учтено {done}/{len(jobs)} · отчёт {path}")
    if generation:
        print(" ".join(f"{key}={value}" for key, value in generation.items()))
    for attempt in report["attempts"]:
        print(attempt["file"], attempt["status"], "— пропуск")
    for i, job in enumerate(jobs[done:]):
        labels = job["classification"]
        marker = "→" if i < count and spent is not None else " "
        print(marker, job["file"], labels["category"], labels["sentiment"],
              "· пример", job["example"] or "—")
    if not args.send:
        print("Предпросмотр. Запросов к API нет.")
        if spent is not None:
            print(f"При отправке будет до {count} запросов.")
        return 0
    print(f"Запросов к OpenRouter в этом запуске — до {count}.", flush=True)
    if done == len(jobs):
        return 0
    if not count:
        print("Недостаточно бюджета для следующей группы с учётом резерва.")
        return 1

    key = os.getenv("LLM_API_KEY") or dotenv_values(ROOT / ".env").get("LLM_API_KEY")
    if not key or not key.strip():
        raise ValueError("Укажи LLM_API_KEY в .env или окружении.")
    client = LLMClient(api_key=key.strip(), base_url=BASE_URL, model=MODEL,
                       reasoning_effort=report["reasoning_effort"], generation=generation)
    for job in jobs[done:done + count]:
        attempt = send_one(client, job, report, path)
        if attempt["status"] != "success":
            if args.local_settings and (isinstance(attempt["error"], list)
                                        or attempt.get("within_limits") is False):
                print(job["file"], "ошибка проверки", attempt["error"], flush=True)
                continue
            print(job["file"], "остановка", attempt["error"])
            return 1
        print(job["file"], attempt["actual_model"], attempt["finish_reason"],
              "схема и лимиты в порядке", attempt["seconds"], "с", flush=True)
    if args.local_settings:
        attempts = report["attempts"]
        passed = sum(a["status"] == "success" for a in attempts)
        print(f"Проверки прошли {passed} из {len(attempts)}. Осталось документов — {len(jobs)-len(attempts)}.")
        return int(passed != len(attempts))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверка динамического промпта через OpenRouter")
    parser.add_argument("--local-settings", action="store_true",
                        help="Шаг 4.6 с параметрами локального прогона и отдельным отчётом")
    parser.add_argument("--send", action="store_true", help="Отправить запросы в OpenRouter")
    parser.add_argument("--spent-today", type=int, help="Общее число запросов за сегодня, включая отчёты 4.5 и 4.6")
    parser.add_argument("--limit", type=int, default=10, help="Максимум новых запросов в этом запуске")
    args = parser.parse_args(argv)
    if args.send and not args.local_settings and args.spent_today is None:
        parser.error("Для отправки укажи --spent-today с учётом предыдущих попыток.")
    if args.spent_today is not None and args.spent_today < 0:
        parser.error("--spent-today должен быть неотрицательным.")
    if not 1 <= args.limit <= 10:
        parser.error("--limit должен быть от 1 до 10.")
    path = LOCAL_SETTINGS_REPORT if args.local_settings else REPORT
    try:
        if not args.send:
            return run(args, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = path.with_suffix(".lock")
        try:
            lock.touch(exist_ok=False)
        except FileExistsError:
            parser.error(f"Отправка уже запущена. Если процесс аварийно завершился, проверь отчёт и удали {lock}.")
        try:
            return run(args, path)
        finally:
            lock.unlink()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
