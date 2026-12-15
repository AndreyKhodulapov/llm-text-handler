import argparse
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from llm_client import LLMClient
from pipeline import process_text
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

    load_dotenv(PROJECT_DIR / ".env")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        parser.error("Укажи LLM_API_KEY в .env или в переменных окружения.")

    model = os.getenv("LLM_MODEL", "google/gemma-4-31b-it:free")
    client = LLMClient(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        model=model,
        reasoning_effort=os.getenv("LLM_REASONING_EFFORT"),
    )

    results = []
    for path in paths:
        logger.info("Обрабатываем %s через %s", path.name, model)
        try:
            result = process_text(read_document(path), client)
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
            results.append({"file": path.name, **result.model_dump()})

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if len(results) == len(paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
