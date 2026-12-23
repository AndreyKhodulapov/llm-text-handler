import argparse
import json
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from classifier import DocumentClassifier
from errors import EmptyInputError
from extraction import validate_input
from graph import PipelineGraph
from pipeline import DEFAULT_INSTRUCTION_LANGUAGE, build_pipeline, process_text
from pipeline_logging import graph_logging, log_attempt, log_event, log_failure, log_finished, log_node
from prompts import EXAMPLES, PROMPTS
from routing import InstructionLanguage
from run_store import RunStore
from schemas import PipelineResponse
from settings import LLMSettings, pipeline_debug, pipeline_log_file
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
            step["error"] = step["error_type"]
    return {
        "file": path.name, "run_id": str(state.context.run_id),
        "calls": state.generation_calls, "judge_calls": state.judge_calls,
        "status": snapshot.status, "stop_reason": snapshot.stop_reason,
        "last_node": snapshot.current_node or snapshot.history[-1].node, "failure_reason": snapshot.failure_reason,
        "generations": state.generations,
        "history": history,
        "prepared": state.prepared_prompt.model_dump() if state.prepared_prompt else None,
        "raw_response": state.raw_response,
        "result": snapshot.result.model_dump() if snapshot.result else None,
    }


def _execute_graph(
    graph: PipelineGraph[PipelineState], state: PipelineState, store: RunStore, *, debug: bool = False,
) -> tuple[RunSnapshot, PipelineResponse]:
    run_id = state.context.run_id
    stage = "graph"
    active_node = None

    def update(current: PipelineState, node: str | None) -> None:
        nonlocal stage, active_node
        active_node = node or active_node
        stage = "snapshot_save"
        store.save(current, node)
        if node is not None:
            stage = node
            current.on_attempt = partial(log_attempt, run_id, node)
            log_event(logging.INFO, event="node_started", run_id=run_id, node=node)

    error_type = None
    try:
        graph.run(state, on_update=update, on_step=partial(log_node, run_id))
        stage = "snapshot_get"
        snapshot = store.get(run_id, state.context.user_id)
        if snapshot is None:
            raise RuntimeError("Отсутствует итоговый снимок запуска.")
        stage = "response"
        public = snapshot.to_response(debug=debug)
    except Exception as exc:
        # The executor records node errors itself. A callback can fail even before the first trace.
        error_type = type(exc).__name__
        state.stop_reason = "error"
        state.result = None
        snapshot = RunSnapshot(
            context=state.context, status="failed", current_node=stage, history=tuple(state.history),
            stop_reason="error", result=None, error=error_type,
        )
        public = PipelineResponse.pending(stage=stage, status="failed", debug=debug)
    finally:
        state.on_attempt = None
    log_finished(state, snapshot, public.status, active_node, error_type)
    return snapshot, public


def _create_report(
    settings: LLMSettings, judge_settings: LLMSettings, instruction_language: InstructionLanguage,
) -> tuple[Path, dict]:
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
        "attempts": [], "results": [],
    }
    return output, report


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
    report = None
    failed = False
    if record:
        try:
            output, report = _create_report(settings, judge_settings, instruction_language)
        except Exception as exc:
            log_failure("report_create", exc)
            failed = True

    for index, path in enumerate(paths, start=1):
        state = None
        snapshot = None
        error = None
        stage = "read"
        try:
            text = read_document(path)
            stage = "validate_input"
            validate_input(text)
            if graph is None and setup_error is None:
                stage = "setup"
                classifier = DocumentClassifier.load()
                stage = "build_pipeline"
                graph = build_pipeline(
                    classifier, settings.create_client,
                    instruction_language=instruction_language,
                    judge_client_factory=judge_settings.create_client,
                )
            if setup_error is not None:
                stage, error = setup_error
                public = PipelineResponse.pending(stage=stage, status="failed", debug=debug)
            else:
                stage = "create_run"
                state = PipelineState(text=text, generations=[] if report is not None else None)
                stage = "graph"
                snapshot, public = _execute_graph(graph, state, store, debug=debug)
        except EmptyInputError as exc:
            log_failure(stage, exc, document=index)
            error = type(exc).__name__
            public = PipelineResponse(status="VALIDATION_ERROR", message_for_user=str(exc), response=None)
        except Exception as exc:
            error = type(exc).__name__
            if stage in ("setup", "build_pipeline"):
                setup_error = (stage, error)
            log_failure(stage, exc, document=index, state=state)
            public = PipelineResponse.pending(stage=stage, status="failed", debug=debug)

        responses.append(public)
        if report is not None:
            try:
                if snapshot is None:
                    attempt = {"file": path.name, "error": error, "calls": 0, "judge_calls": 0}
                else:
                    attempt = _graph_attempt(path, state, snapshot)
                report["attempts"].append(attempt)
                if public.response is not None:
                    report["results"].append(public.response.model_dump())
                _write_report(output, report)
            except Exception as exc:
                log_failure("report_write", exc, document=index, state=state)
                failed = True

    print(json.dumps([item.model_dump() for item in responses], ensure_ascii=False, indent=2))
    return int(failed or any(item.status != "DONE" for item in responses))


def main() -> int:
    try:
        return _main()
    except Exception as exc:
        log_failure("cli", exc)
        return 1


def _main() -> int:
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
    if args.graph:
        with graph_logging(pipeline_log_file()):
            try:
                settings = LLMSettings.from_env(graph=True, local=args.record == "local")
                return run_local_graph(paths, settings, record=bool(args.record))
            except Exception as exc:
                log_failure("cli", exc)
                return 1

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        settings = LLMSettings.from_env(graph=False, local=args.record == "local")
    except ValueError as exc:
        parser.error(str(exc))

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
