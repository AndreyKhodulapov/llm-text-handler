import argparse
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from app.graph.classification_pipeline import render_prompt
from app.graph.routing import select_instructions
from app.graph.schemas import PreparedPrompt
from app.models.classifier import (
    CATEGORY_MODEL,
    CATEGORY_REVISION,
    INTENT_THRESHOLD,
    SENTIMENT_MODEL,
    SENTIMENT_REVISION,
    DocumentClassifier,
)
from experiments.utils import read_document, write_report

PROJECT_DIR = Path(__file__).resolve().parents[1]
VERSION = "v2_routed"
logger = logging.getLogger(__name__)


def prepare_prompt(text: str, classifier: DocumentClassifier) -> PreparedPrompt:
    """Keep the original routed prompt without examples for classify.py."""
    return render_prompt(text, classifier.classify(text))


def _parse_args() -> tuple[list[Path], bool]:
    parser = argparse.ArgumentParser(description="Классифицировать документы и собрать промпты без вызова LLM")
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=PROJECT_DIR / "sample_inputs",
        help="текстовый файл или каталог с .txt файлами (по умолчанию sample_inputs)",
    )
    parser.add_argument("--record", action="store_true", help="Сохранить отчёт в experiments/local/")
    args = parser.parse_args()

    if args.path.is_dir():
        paths = sorted(path for path in args.path.glob("*.txt") if path.is_file())
        if not paths:
            parser.error(f"В каталоге {args.path} нет .txt файлов.")
    elif args.path.is_file():
        paths = [args.path]
    else:
        parser.error(f"Файл или каталог не найден: {args.path}")
    return paths, args.record


def main() -> int:
    paths, record = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    started = datetime.now(timezone.utc)
    logger.info("Загружаем модели для классификации категории, намерения и тональности")
    start = perf_counter()
    try:
        classifier = DocumentClassifier.load()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.error("Не удалось загрузить модели: %s", exc)
        return 1
    load_seconds = round(perf_counter() - start, 3)
    logger.info("Модели загружены за %.3f с", load_seconds)

    results = []
    attempts = []
    if record:
        directory = PROJECT_DIR / "experiments" / "local"
        output = directory / f"{VERSION}_{started:%Y%m%dT%H%M%S%fZ}.json"
        report = {
            "version": VERSION,
            "models": {
                "category": {"name": CATEGORY_MODEL, "revision": CATEGORY_REVISION},
                "intent": {"name": CATEGORY_MODEL, "revision": CATEGORY_REVISION, "threshold": INTENT_THRESHOLD},
                "sentiment": {"name": SENTIMENT_MODEL, "revision": SENTIMENT_REVISION},
            },
            "started_at": started.isoformat(),
            "load_seconds": load_seconds,
            "attempts": attempts,
            "results": results,
        }
        try:
            directory.mkdir(parents=True, exist_ok=True)
            write_report(output, report)
        except OSError as exc:
            logger.error("Не удалось создать отчёт: %s", exc)
            return 1
        logger.info("Файл отчёта: %s", output)

    for path in paths:
        logger.info("Обрабатываем %s", path.name)
        start = perf_counter()
        try:
            prepared = prepare_prompt(read_document(path), classifier)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.error("%s: %s", path.name, exc)
            attempt = {"file": path.name, "success": False, "error": str(exc)}
        else:
            results.append({"file": path.name, **prepared.model_dump()})
            attempt = {"file": path.name, "success": True}
            if record:
                attempt["instructions"] = asdict(select_instructions(prepared.classification))

        if record:
            attempt["seconds"] = round(perf_counter() - start, 3)
            attempts.append(attempt)
            try:
                write_report(output, report)
            except OSError as exc:
                logger.error("Не удалось обновить отчёт: %s", exc)
                return 1

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if len(results) == len(paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
