import argparse
import json
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from classifier import DocumentClassifier
from pipeline import DEFAULT_INSTRUCTION_LANGUAGE, build_pipeline, process_text
from prompts import EXAMPLES, PROMPTS
from routing import InstructionLanguage
from run_store import RunStore
from settings import LLMSettings
from state import PipelineState
from utils import read_document

PROJECT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def _write_report(output: Path, report: dict) -> None:
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)


def run_local_graph(
    paths: list[Path],
    settings: LLMSettings,
    *,
    record: bool,
    instruction_language: InstructionLanguage = DEFAULT_INSTRUCTION_LANGUAGE,
    number_guidance: bool = False,
) -> int:
    graph = build_pipeline(
        DocumentClassifier.load(), settings.create_client,
        instruction_language=instruction_language, number_guidance=number_guidance,
    )
    store = RunStore()
    results = []
    attempts = []
    if record:
        started = datetime.now(timezone.utc)
        output = PROJECT_DIR / "experiments/local" / f"graph_{started:%Y%m%dT%H%M%S%fZ}.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "base_url": settings.base_url,
            "model": settings.model,
            "reasoning_effort": settings.reasoning_effort,
            "generation": settings.generation,
            "started_at": started.isoformat(), "version": "v2_routed",
            "instruction_language": instruction_language,
            "number_guidance": number_guidance,
            "examples_sha256": sha256(EXAMPLES.read_bytes()).hexdigest(),
            "attempts": attempts, "results": results,
        }
        logger.info("Файл эксперимента: %s", output)

    for path in paths:
        try:
            text = read_document(path)
        except (OSError, UnicodeError) as exc:
            logger.error("%s: %s", path.name, exc)
            attempts.append({"file": path.name, "error": str(exc), "calls": 0, "judge_calls": 0})
        else:
            state = graph.run(PipelineState(text=text), on_update=store.save)
            for step in state.history:
                logger.log(
                    logging.ERROR if step.error else logging.INFO,
                    "%s %s %.1f ms — %s", path.name, step.node, step.duration_ms, step.error or step.result,
                )
            logger.info("%s stop_reason=%s", path.name, state.stop_reason)
            if state.stop_reason == "completed" and state.result is not None:
                results.append(state.result.model_dump())
            if record:
                attempts.append({
                    "file": path.name, "run_id": str(state.context.run_id),
                    "calls": state.generation_calls, "judge_calls": state.judge_calls,
                    "stop_reason": state.stop_reason,
                    "history": [asdict(step) for step in state.history],
                    "prepared": state.prepared_prompt.model_dump() if state.prepared_prompt else None,
                    "raw_response": state.raw_response,
                    "result": state.result.model_dump() if state.result else None,
                })
        if record:
            _write_report(output, report)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if len(results) == len(paths) else 1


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
    parser.add_argument("--graph", action="store_true", help="Запустить граф с локальной моделью из .env")
    parser.add_argument(
        "--number-guidance", action="store_true",
        help="Добавить в промпт генератора инструкцию о точности чисел (только с --graph)",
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

    if args.skip:
        if not args.path.is_dir() or args.skip not in {path.name for path in paths}:
            parser.error("--skip требует имя файла из выбранного каталога.")
        paths = [path for path in paths if path.name != args.skip]
        if not paths:
            parser.error("После --skip нет файлов для обработки.")

    if args.graph and args.record == "api":
        parser.error("Для локального графа используйте --record local.")
    if args.number_guidance and not args.graph:
        parser.error("--number-guidance требует --graph.")

    load_dotenv(PROJECT_DIR / ".env")
    try:
        settings = LLMSettings.from_env(graph=args.graph, local=args.record == "local")
    except ValueError as exc:
        parser.error(str(exc))

    if args.graph:
        try:
            return run_local_graph(
                paths, settings, record=bool(args.record), number_guidance=args.number_guidance
            )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.error("Не удалось запустить граф или сохранить отчёт: %s", exc)
            return 1

    version = os.getenv("PROMPT_VERSION", "v0").strip()
    if version not in PROMPTS:
        parser.error(f"Неизвестная PROMPT_VERSION={version}. Доступны {', '.join(PROMPTS)}")
    logger.info("Версия промпта: %s", version)
    client = settings.create_client()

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
        logger.info("Обрабатываем %s через %s", path.name, settings.model)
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
                "model": settings.model,
                "reasoning_effort": settings.reasoning_effort,
                "started_at": started.isoformat(),
                "calls": client.calls,
                "attempts": attempts,
                "results": results,
            }
            _write_report(output, report)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if len(results) == len(paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
