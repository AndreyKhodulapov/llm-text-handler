from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol
from uuid import UUID, uuid4

from extraction import ExtractedMeaning
from graph import StepTrace, StopReason
from schemas import ClassificationResult, PreparedPrompt, StructuredTextResult
from self_check import SelfCheckResult

type RunStatus = Literal["running", "succeeded", "failed"]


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
    self_check: SelfCheckResult | None = None
    generation_calls: int = 0
    _client: GenerationClient | None = field(default=None, init=False, repr=False)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        client_factory: Callable[[], GenerationClient],
    ) -> str:
        """Create the client on first use and capture details even on failure."""
        if self._client is None:
            self._client = client_factory()
        self.generation_calls += 1
        try:
            return self._client.complete(system_prompt, user_prompt)
        finally:
            self.step_metadata.update(self._client.metadata)
            self.step_metadata["calls"] = self.generation_calls
            if self._client.usage is not None:
                self.step_metadata["usage"] = self._client.usage


@dataclass(frozen=True)
class RunSnapshot:
    context: RunContext
    status: RunStatus
    current_node: str | None
    history: tuple[StepTrace, ...]
    stop_reason: StopReason | None
    result: StructuredTextResult | None
    error: str | None
