from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol
from uuid import UUID, uuid4

from openai import APIError, APIStatusError

from errors import ModelResponseError, is_retryable_api_error
from extraction import ExtractedMeaning
from graph import END, StepTrace, StopReason
from schemas import ClassificationResult, JudgeResult, PipelineResponse, PreparedPrompt, StructuredTextResult

type RunStatus = Literal["queued", "running", "succeeded", "failed"]


class GenerationClient(Protocol):
    metadata: dict[str, object]
    usage: dict[str, int | None] | None

    def complete(self, system_prompt: str, user_prompt: str, /) -> str: ...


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
    prepared_prompt: PreparedPrompt | None = None
    example_key: str | None = None
    raw_response: str | None = None
    result: StructuredTextResult | None = None
    needs_judge: bool = False
    self_check: JudgeResult | None = None
    generation_calls: int = 0
    judge_calls: int = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        client_factory: Callable[[], GenerationClient],
        role: Literal["generator", "judge"],
    ) -> str:
        """Each operation owns its client and records even unsuccessful calls."""
        client = client_factory()
        if role == "judge":
            self.judge_calls += 1
            calls = self.judge_calls
        else:
            self.generation_calls += 1
            calls = self.generation_calls
        try:
            return client.complete(system_prompt, user_prompt)
        except ModelResponseError as exc:
            self.step_metadata.update(error_kind=f"{role}_format", reason=exc.reason, **exc.details)
            raise
        except APIError as exc:
            self.step_metadata.update(
                error_kind=f"{role}_call", reason=type(exc).__name__, retryable=is_retryable_api_error(exc),
            )
            if isinstance(exc, APIStatusError):
                self.step_metadata["status_code"] = exc.status_code
            raise
        finally:
            self.step_metadata.update(client.metadata)
            self.step_metadata["calls"] = calls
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

    def to_response(self, *, debug: bool = False) -> PipelineResponse:
        """Only a successfully completed run can publish its candidate."""
        if self.status != "succeeded":
            return PipelineResponse.pending(
                stage=self.current_node or self.status, status=self.status, debug=debug,
            )
        suffix = f" [stage={END}, status={self.status}]" if debug else ""
        return PipelineResponse(
            status="DONE", message_for_user=f"Ваш запрос успешно обработан{suffix}", response=self.result,
        )
