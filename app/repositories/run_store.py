from copy import deepcopy
from threading import Lock
from uuid import UUID

from app.graph.state import PipelineState, RunSnapshot, RunStatus


class RunStore:
    """Keep the latest snapshot of each run in this process."""

    def __init__(self) -> None:
        self._runs: dict[UUID, RunSnapshot] = {}
        self._lock = Lock()

    def save(self, state: PipelineState, current_node: str | None) -> None:
        """Use as graph.run(state, on_update=store.save)."""
        status: RunStatus
        error = None
        if state.stop_reason == "error":
            status = "failed"
            current_node = state.history[-1].node
            error = state.history[-1].error
        elif state.stop_reason == "completed":
            status = "succeeded"
        else:
            status = "running"

        snapshot = RunSnapshot(
            context=state.context,
            status=status,
            current_node=current_node,
            history=deepcopy(tuple(state.history)),
            stop_reason=state.stop_reason,
            result=deepcopy(state.result),
            error=error,
        )
        run_id = state.context.run_id
        with self._lock:
            previous = self._runs.get(run_id)
            if previous is not None and previous.context.user_id != state.context.user_id:
                raise ValueError("Нельзя изменить владельца запуска")
            self._runs[run_id] = snapshot

    def get(self, run_id: UUID, user_id: str) -> RunSnapshot | None:
        with self._lock:
            snapshot = self._runs.get(run_id)
        if snapshot is None or snapshot.context.user_id != user_id:
            return None
        return deepcopy(snapshot)
