from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol, Self
from uuid import UUID, uuid4

from openai import APIError
from pydantic import BaseModel

from app.graph.extraction import ExtractedMeaning
from app.graph.graph import StepTrace, StopReason
from app.graph.prompts import CorrectionFeedback
from app.graph.routing import InstructionLanguage
from app.graph.schemas import (
    ClassificationResult, JudgeResult, PipelineResponse, PreparedPrompt, StructuredTextResult, WordRepair,
)
from app.models.llm_client import complete_with_retry

type RunStatus = Literal["queued", "running", "succeeded", "failed"]


class GenerationClient(Protocol):
    model: str
    raw_response: str | None
    metadata: dict[str, object]
    usage: dict[str, int | None] | None

    def complete(
        self, system_prompt: str, user_prompt: str, /, *, response_schema: type[BaseModel] | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class RunContext:
    user_id: str = "local"
    run_id: UUID = field(default_factory=uuid4, init=False)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class PipelineState:
    """Mutable state owned by one document run."""

    text: str
    context: RunContext = field(default_factory=RunContext)
    history: list[StepTrace] = field(default_factory=list)
    stop_reason: StopReason | None = None
    step_result: str | None = None
    step_metadata: dict[str, object] = field(default_factory=dict)
    extracted: ExtractedMeaning | None = None
    classification: ClassificationResult | None = None
    instruction_language: InstructionLanguage = "ru"
    prepared_prompt: PreparedPrompt | None = None
    example_key: str | None = None
    generation_number: int = 1
    judge_attempt: int = 0
    judge_format_reason: str | None = None
    # Only --record local retains previous prompts and generator outputs.
    generations: list[dict[str, object]] | None = field(default=None, repr=False)
    correction_feedback: CorrectionFeedback | WordRepair | None = field(default=None, repr=False)
    raw_response: str | None = None
    candidate: StructuredTextResult | None = None
    result: StructuredTextResult | None = None
    self_check: JudgeResult | None = None
    generation_calls: int = 0
    judge_calls: int = 0
    on_attempt: Callable[[str, int, dict[str, object]], None] | None = field(default=None, repr=False)

    @property
    def can_correct(self) -> bool:
        return self.instruction_language == "ru" and self.generation_number == 1

    @property
    def can_retry_judge(self) -> bool:
        return self.judge_attempt == 1 and self.judge_format_reason is not None

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        client_factory: Callable[[], GenerationClient],
        role: Literal["generator", "judge"],
    ) -> str:
        """Each operation owns its client and records even unsuccessful calls."""
        self.step_metadata.update(role=role, generation_number=self.generation_number)
        client = client_factory()
        attempts: list[dict[str, object]] = []
        self.step_metadata["api_attempts"] = attempts

        def record_attempt(attempt: dict[str, object]) -> None:
            attempt["attempt"] = len(attempts) + 1
            if client.usage is not None:
                attempt["usage"] = client.usage.copy()
            attempts.append(attempt)
            if role == "judge":
                self.judge_calls += 1
                self.step_metadata["calls"] = self.judge_calls
            else:
                self.generation_calls += 1
                self.step_metadata["calls"] = self.generation_calls
            if self.on_attempt is not None:
                # Keep the full response out of step history and progress snapshots.
                self.on_attempt(role, self.generation_number, {
                    **attempt,
                    "judge_attempt": self.judge_attempt if role == "judge" else None,
                    "model": client.model,
                    "actual_model": client.metadata.get("actual_model"),
                    "finish_reason": client.metadata.get("finish_reason"),
                    "raw_response": client.raw_response,
                })

        def request() -> str:
            if role == "generator" and isinstance(self.correction_feedback, WordRepair):
                return client.complete(system_prompt, user_prompt, response_schema=self.correction_feedback.schema)
            return client.complete(system_prompt, user_prompt)

        try:
            return complete_with_retry(request, on_attempt=record_attempt)
        except APIError:
            self.step_metadata["error_kind"] = f"{role}_call"
            for key in ("reason", "retryable", "status_code"):
                if key in attempts[-1]:
                    self.step_metadata[key] = attempts[-1][key]
            raise
        finally:
            self.step_metadata.update(client.metadata)
            if client.usage is not None:
                self.step_metadata["usage"] = client.usage


@dataclass(frozen=True)
class RunSnapshot:
    context: RunContext
    status: RunStatus
    current_node: str | None
    history: tuple[StepTrace, ...]
    stop_reason: StopReason | None
    result: StructuredTextResult | None
    error: str | None

    @classmethod
    def queued(cls, context: RunContext) -> Self:
        return cls(
            context=context, status="queued", current_node=None, history=(),
            stop_reason=None, result=None, error=None,
        )

    @classmethod
    def reading_document(cls, context: RunContext) -> Self:
        return cls(
            context=context, status="running", current_node="read_document", history=(),
            stop_reason=None, result=None, error=None,
        )

    @classmethod
    def failed_before_graph(cls, context: RunContext, stage: str, error: Exception) -> Self:
        return cls(
            context=context, status="failed", current_node=stage, history=(),
            stop_reason="error", result=None, error=type(error).__name__,
        )

    @classmethod
    def from_state(cls, state: PipelineState, current_node: str | None, *, error: str | None = None) -> Self:
        """Freeze the current progress or the outcome of a completed graph."""
        status: RunStatus = "running"
        if state.stop_reason == "error":
            status = "failed"
            # A callback may fail before the first trace or between successful nodes.
            if error is None and state.history:
                current_node = state.history[-1].node
                error = state.history[-1].error
        elif state.stop_reason == "completed":
            status = "succeeded"

        return cls(
            context=state.context, status=status, current_node=current_node,
            history=deepcopy(tuple(state.history)), stop_reason=state.stop_reason,
            result=deepcopy(state.result) if status == "succeeded" else None, error=error,
        )

    @property
    def failure_reason(self) -> str | None:
        if self.status != "failed":
            return None
        if not self.history or not self.history[-1].error:
            return "execution_error"
        return str(self.history[-1].metadata.get("error_kind", "execution_error"))

    def to_response(self) -> PipelineResponse:
        """Only a successfully completed run can publish its candidate."""
        if self.status == "failed":
            return PipelineResponse.failed()
        if self.status != "succeeded":
            return PipelineResponse.pending()
        return PipelineResponse(
            status="DONE", message_for_user="Ваш запрос успешно обработан", response=self.result,
        )
