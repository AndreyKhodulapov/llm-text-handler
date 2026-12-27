"""Graph events include model outputs, but never prompts, SDK objects or raw exceptions."""

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from logging.handlers import RotatingFileHandler
from pathlib import Path
from uuid import UUID

from app.core.errors import ModelResponseError
from app.graph.graph import StepTrace
from app.graph.schemas import unique_json_object
from app.graph.state import PipelineState, RunSnapshot

logger = logging.getLogger(__name__)


def _json_default(value: object) -> str:
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Unsupported log field type: {type(value).__name__}")


class JsonLinesFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        fields = getattr(record, "fields", {})
        entry.update((key, value) for key, value in fields.items() if key not in entry)
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False, default=_json_default)
        # Preserve malformed Unicode in raw model text as JSON escapes in both streams.
        return line.encode("utf-8", errors="backslashreplace").decode("utf-8")


class _LogFile(RotatingFileHandler):
    def handleError(self, record: logging.LogRecord) -> None:
        # StreamHandler normally prints a traceback and the failed record to stderr.
        self.setLevel(logging.CRITICAL + 1)
        log_failure("log_write", sys.exception())

    def close(self) -> None:
        try:
            super().close()
        except Exception as exc:
            if self.level <= logging.CRITICAL:
                log_failure("log_close", exc)


@contextmanager
def graph_logging(path: Path | None) -> Iterator[None]:
    """Scope handlers and SDK verbosity to the CLI invocation or application lifespan."""
    with ExitStack() as stack:
        for name in ("openai", "httpx", "httpcore"):
            sdk_logger = logging.getLogger(name)
            stack.callback(sdk_logger.setLevel, sdk_logger.level)
            sdk_logger.setLevel(max(logging.WARNING, sdk_logger.getEffectiveLevel()))
        stack.callback(logger.setLevel, logger.level)
        logger.setLevel(logging.INFO)
        stack.callback(setattr, logger, "propagate", logger.propagate)
        logger.propagate = False
        formatter = JsonLinesFormatter()

        def attach(handler: logging.Handler) -> None:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            stack.callback(handler.close)
            stack.callback(logger.removeHandler, handler)

        attach(logging.StreamHandler())
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                attach(_LogFile(path, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"))
            except Exception as exc:
                log_failure("log_open", exc)
        yield


def log_event(level: int, *, event: str, **fields: object) -> None:
    logger.log(level, event, extra={"fields": fields})


def log_failure(
    stage: str, exc: Exception, *, document: int | None = None, state: PipelineState | None = None,
) -> None:
    log_event(
        logging.ERROR, event="error", stage=stage, error_type=type(exc).__name__, outcome="failed",
        document=document, run_id=state.context.run_id if state else None,
        node=state.history[-1].node if state and state.history else None,
    )


def _parse_float(value: str) -> float:
    number = float(value)
    if Decimal(str(number)) != Decimal(value):
        raise ModelResponseError("number_precision", "При записи числа в журнал теряется точность.")
    return number


def _parse_output(raw: str | None) -> tuple[object, str | None]:
    if raw is None:
        return None, None
    if not raw.strip():
        return None, "empty_response"
    try:
        output = json.loads(raw, object_pairs_hook=unique_json_object, parse_float=_parse_float)
        # Even valid-looking input can decode to lone surrogates or non-finite numbers.
        json.dumps(output, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ModelResponseError as exc:
        return None, exc.reason
    except (ValueError, InvalidOperation, RecursionError):
        return None, "json_invalid"
    return output, None


def log_attempt(run_id: UUID, node: str, role: str, generation_number: int, attempt: dict) -> None:
    # Usage comes from the provider and may contain arbitrary strings in numeric fields.
    usage = {k: v for k, v in attempt.get("usage", {}).items() if type(v) is int}
    raw = attempt["raw_response"]
    output, output_error = _parse_output(raw)
    actual_model = attempt["actual_model"]
    finish_reason = attempt["finish_reason"]
    log_event(
        logging.WARNING if attempt["status"] == "error" else logging.INFO,
        event="api_attempt", run_id=run_id, node=node, generation_number=generation_number,
        role=role, judge_attempt=attempt["judge_attempt"], attempt=attempt["attempt"],
        model=attempt["model"], actual_model=actual_model if isinstance(actual_model, str) else None,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        raw_response=raw, output=output, output_error=output_error,
        status=attempt["status"], reason=attempt.get("reason"), status_code=attempt.get("status_code"),
        retryable=attempt.get("retryable"), retry_delay_seconds=attempt.get("retry_delay_seconds"),
        prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
        reasoning_tokens=usage.get("reasoning_tokens"),
    )


def log_node(run_id: UUID, step: StepTrace) -> None:
    meta = step.metadata
    kind = meta.get("error_kind") or ("execution_error" if step.error else None)
    if step.error:
        level, outcome = logging.ERROR, "failed"
    elif kind:
        level, outcome = logging.WARNING, "retry_judge" if kind == "judge_format" else "correction"
    else:
        level, outcome = logging.INFO, "success"
    log_event(
        level, event="node", run_id=run_id, node=step.node, generation_number=meta.get("generation_number"),
        judge_attempt=meta.get("judge_attempt"), duration_ms=round(step.duration_ms, 3),
        outcome=outcome,
        stage=step.error_stage, error_type=step.error_type, error_kind=kind,
        reason=meta.get("reason"), field=meta.get("field"),
        limit=meta.get("limit"), actual=meta.get("actual"), status_code=meta.get("status_code"),
        retryable=meta.get("retryable"), verdict=meta.get("verdict"), issues=meta.get("issues"),
        route=meta.get("route"),
        min_entailment=meta.get("min_entailment"), threshold=meta.get("threshold"),
        transition_reason=step.transition_reason, next_node=step.next_node,
    )


def log_finished(
    state: PipelineState, snapshot: RunSnapshot, public_status: str, node: str | None, error_type: str | None,
) -> None:
    log_event(
        logging.ERROR if snapshot.status == "failed" else logging.INFO,
        event="run_finished", run_id=snapshot.context.run_id, status=snapshot.status, public_status=public_status,
        stop_reason=snapshot.stop_reason, last_node=node, failure_reason=snapshot.failure_reason,
        stage=snapshot.current_node if error_type else None, error_type=error_type,
        generations=sum(step.metadata.get("role") == "generator" for step in snapshot.history),
        generator_calls=state.generation_calls, judge_calls=state.judge_calls,
    )
