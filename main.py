import argparse
import json
import logging
import os
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from classifier import DocumentClassifier
from errors import EmptyInputError
from extraction import validate_input
from pipeline import DEFAULT_INSTRUCTION_LANGUAGE, build_pipeline, process_text
from prompts import EXAMPLES, PROMPTS
from routing import InstructionLanguage
from run_store import RunStore
from schemas import PipelineResponse
from settings import LLMSettings, pipeline_debug
from state import PipelineState, RunSnapshot
from utils import read_document

PROJECT_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


def _write_report(output: Path, report: dict) -> None:
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)


def _graph_attempt(path: Path, state: PipelineState, snapshot: RunSnapshot) -> dict:
    history = [asdict(step) for step in snapshot.history]
    for step in history:
        # SDK and runtime exceptions may echo credentials. Structured details live in metadata.
        if step["error"] and step["metadata"].get("error_kind") not in ("generator_format", "judge_format"):
            step["error"] = step["error"].partition(":")[0]
    return {
        "file": path.name, "run_id": str(state.context.run_id),
        "calls": state.generation_calls, "judge_calls": state.judge_calls,
        "status": snapshot.status, "stop_reason": snapshot.stop_reason,
        "last_node": snapshot.history[-1].node, "failure_reason": snapshot.failure_reason,
        "generations": state.generations,
        "history": history,
        "prepared": state.prepared_prompt.model_dump() if state.prepared_prompt else None,
        "raw_response": state.raw_response,
        "result": state.result.model_dump() if state.result else None,
    }


def _log_event(level: int, **fields: object) -> None:
    logger.log(level, " ".join(f"{key}={value}" for key, value in fields.items() if value is not None))


def _log_run(state: PipelineState, snapshot: RunSnapshot) -> None:
    # Only project known fields. Trace results, exceptions and diagnostics may contain document data.
    run_id = snapshot.context.run_id
    for step in snapshot.history:
        meta = step.metadata
        context = dict(run_id=run_id, node=step.node, generation_number=meta.get("generation_number"))
        for attempt in meta.get("api_attempts", []):
            usage = attempt.get("usage", {})
            _log_event(
                logging.WARNING if attempt["status"] == "error" else logging.INFO,
                event="api_attempt", **context, role=meta["role"], attempt=attempt["attempt"],
                status=attempt["status"], reason=attempt.get("reason"), status_code=attempt.get("status_code"),
                retryable=attempt.get("retryable"), retry_delay_seconds=attempt.get("retry_delay_seconds"),
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=usage.get("reasoning_tokens"),
            )
        kind = meta.get("error_kind") or ("execution_error" if step.error else None)
        level = logging.ERROR if step.error else logging.WARNING if kind else logging.INFO
        _log_event(
            level, event="node", **context, duration_ms=round(step.duration_ms, 3),
            outcome="failed" if step.error else "correction" if kind else "success",
            error_kind=kind, reason=meta.get("reason"), field=meta.get("field"),
            limit=meta.get("limit"), actual=meta.get("actual"), status_code=meta.get("status_code"),
            retryable=meta.get("retryable"), verdict=meta.get("verdict"), route=meta.get("route"),
            min_entailment=meta.get("min_entailment"), threshold=meta.get("threshold"),
            transition_reason=step.transition_reason, next_node=step.next_node or "none",
        )
    _log_event(
        logging.ERROR if snapshot.status == "failed" else logging.INFO,
        event="run_finished", run_id=run_id, status=snapshot.status, public_status=snapshot.to_response().status,
        stop_reason=snapshot.stop_reason, last_node=snapshot.history[-1].node, failure_reason=snapshot.failure_reason,
        generations=sum(step.metadata.get("role") == "generator" for step in snapshot.history),
        generator_calls=state.generation_calls, judge_calls=state.judge_calls,
    )


def run_local_graph(
    paths: list[Path],
    settings: LLMSettings,
    *,
    record: bool,
    instruction_language: InstructionLanguage = DEFAULT_INSTRUCTION_LANGUAGE,
) -> int:
    debug = pipeline_debug()
    judge_settings = settings.judge_from_env()
    graph = None
    setup_error = None
    store = RunStore()
    responses: list[PipelineResponse] = []
    results = []  # Keep the flat accepted results for local experiment readers.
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
            "timeout_seconds": settings.timeout_seconds,
            "judge": {
                "base_url": judge_settings.base_url,
                "model": judge_settings.model,
                "reasoning_effort": judge_settings.reasoning_effort,
                "generation": judge_settings.generation,
                "timeout_seconds": judge_settings.timeout_seconds,
            },
            "started_at": started.isoformat(), "version": "v2_routed",
            "instruction_language": instruction_language,
            "examples_sha256": sha256(EXAMPLES.read_bytes()).hexdigest(),
            "attempts": attempts, "results": results,
        }
        logger.info("Файл эксперимента: %s", output)

    for path in paths:
        state = None
        error = None
        try:
            text = read_document(path)
            validate_input(text)
        except EmptyInputError as exc:
            logger.error("%s: %s", path.name, exc)
            error = str(exc)
            public = PipelineResponse(status="VALIDATION_ERROR", message_for_user=error, response=None)
        except (OSError, UnicodeError) as exc:
            logger.error("%s: ошибка чтения (%s)", path.name, type(exc).__name__)
            error = str(exc)
            public = PipelineResponse.pending(stage="read", status="failed", debug=debug)
        else:
            if graph is None and setup_error is None:
                try:
                    classifier = DocumentClassifier.load()
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    logger.error("Ошибка загрузки классификатора (%s)", type(exc).__name__)
                    setup_error = type(exc).__name__
                else:
                    graph = build_pipeline(
                        classifier, settings.create_client,
                        instruction_language=instruction_language,
                        judge_client_factory=judge_settings.create_client,
                    )
            if graph is None:
                error = setup_error
                public = PipelineResponse.pending(stage="setup", status="failed", debug=debug)
            else:
                state = PipelineState(text=text, generations=[] if record else None)
                graph.run(state, on_update=store.save)
                snapshot = store.get(state.context.run_id, state.context.user_id)
                if snapshot is None:
                    raise RuntimeError("Отсутствует итоговый снимок запуска.")
                _log_run(state, snapshot)
                public = snapshot.to_response(debug=debug)
        responses.append(public)
        if record:
            if state is None:
                attempts.append({"file": path.name, "error": error, "calls": 0, "judge_calls": 0})
            else:
                attempts.append(_graph_attempt(path, state, snapshot))
            if public.response is not None:
                results.append(public.response.model_dump())
            _write_report(output, report)

    print(json.dumps([item.model_dump() for item in responses], ensure_ascii=False, indent=2))
    return 0 if all(item.status == "DONE" for item in responses) else 1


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

    load_dotenv(PROJECT_DIR / ".env")
    try:
        settings = LLMSettings.from_env(graph=args.graph, local=args.record == "local")
    except ValueError as exc:
        parser.error(str(exc))

    if args.graph:
        # OPENAI_LOG=debug can expose full prompts via the SDK's request logger.
        with ExitStack() as stack:
            for name in ("openai", "httpx", "httpcore"):
                sdk_logger = logging.getLogger(name)
                stack.callback(sdk_logger.setLevel, sdk_logger.level)
                sdk_logger.setLevel(max(logging.WARNING, sdk_logger.getEffectiveLevel()))
            stack.callback(logger.setLevel, logger.level)
            logger.setLevel(logging.INFO)
            try:
                return run_local_graph(paths, settings, record=bool(args.record))
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.error("Не удалось запустить граф или сохранить отчёт (%s)", type(exc).__name__)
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
