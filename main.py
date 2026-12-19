import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from llm_client import LLMClient
from pipeline import process_text
from prompts import PROMPTS
from utils import read_document

PROJECT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Обработать текст через LLM")
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=PROJECT_DIR / "sample_inputs",
        help="текстовый файл или каталог с .txt файлами (по умолчанию sample_inputs)",
    )
    parser.add_argument("--record", choices=["api", "local"], help="Сохранить эксперимент в выбранный каталог")
    parser.add_argument("--skip", metavar="FILE", help="Пропустить один файл каталога по имени")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.path.is_dir():
        paths = sorted(path for path in args.path.glob("*.txt") if path.is_file())
        if not paths:
            parser.error(f"В каталоге {args.path} нет .txt файлов.")
    elif args.path.is_file():
        paths = [args.path]
    else:
        parser.error(f"Файл или каталог не найден: {args.path}")

    if args.skip:
        if not args.path.is_dir() or args.skip not in {path.name for path in paths}:
            parser.error("--skip требует имя файла из выбранного каталога.")
        paths = [path for path in paths if path.name != args.skip]
        if not paths:
            parser.error("После --skip нет файлов для обработки.")

    load_dotenv(PROJECT_DIR / ".env")
    version = os.getenv("PROMPT_VERSION", "v0").strip()
    if version not in PROMPTS:
        parser.error(f"Неизвестная PROMPT_VERSION={version}. Доступны {', '.join(PROMPTS)}")
    logger.info("Версия промпта: %s", version)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        parser.error("Укажи LLM_API_KEY в .env или в переменных окружения.")

    model = os.getenv("LLM_MODEL", "google/gemma-4-31b-it:free")
    effort = os.getenv("LLM_REASONING_EFFORT")
    base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    if args.record == "local" and urlsplit(base_url).hostname not in {
        "localhost", "127.0.0.1", "::1"
    }:
        parser.error("Для --record local укажи локальный LLM_BASE_URL.")
    client = LLMClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        reasoning_effort=effort,
    )

    results = []
    attempts = []
    if args.record:
        directory = PROJECT_DIR / "experiments" / args.record
        directory.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc)
        output = directory / f"{version}_{started:%Y%m%dT%H%M%S%fZ}.json"
        output.touch(exist_ok=False)
        logger.info("Файл эксперимента: %s", output)


    for path in paths:
        logger.info("Обрабатываем %s через %s", path.name, model)
        before = client.calls
        start = perf_counter()
        success = False
        try:
            result = process_text(read_document(path), client, PROMPTS[version])
        except APIStatusError as exc:
            logger.error("%s: API вернул HTTP %d", path.name, exc.status_code)
        except APITimeoutError:
            logger.error("%s: время ожидания ответа API истекло", path.name)
        except APIConnectionError:
            logger.error("%s: не удалось связаться с API", path.name)
        except APIError:
            logger.error("%s: не удалось получить ответ от API", path.name)
        except (OSError, ValueError) as exc:
            logger.error("%s: %s", path.name, exc)
        else:
            success = True
            results.append({"file": path.name, **result.model_dump()})

        if args.record:
            attempts.append({
                "file": path.name,
                "success": success,
                "seconds": round(perf_counter() - start, 3),
                "calls": client.calls - before,
                **(client.metadata if client.calls > before else {}),
                "usage": client.usage if client.calls > before else None,
            })
            report = {
                "version": version,
                "model": model,
                "reasoning_effort": effort,
                "started_at": started.isoformat(),
                "calls": client.calls,
                "attempts": attempts,
                "results": results,
            }
            temporary = output.with_suffix(".tmp")
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(output)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if len(results) == len(paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
