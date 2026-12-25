from copy import deepcopy
from threading import Lock
from uuid import UUID

from app.graph.state import PipelineState, RunContext, RunSnapshot


class RunRepository:
    """Keep the latest snapshot of each run in this process."""

    def __init__(self) -> None:
        self._runs: dict[UUID, RunSnapshot] = {}
        self._lock = Lock()

    def register(self, context: RunContext) -> None:
        with self._lock:
            if context.run_id in self._runs:
                raise ValueError("Запуск уже зарегистрирован")
            self._runs[context.run_id] = RunSnapshot.queued(context)

    def remove_queued(self, run_id: UUID) -> None:
        """Roll back a submission only while it is still queued."""
        with self._lock:
            snapshot = self._runs.get(run_id)
            if snapshot is not None and snapshot.status == "queued":
                del self._runs[run_id]

    def get_context(self, run_id: UUID) -> RunContext:
        """Worker-only lookup of the immutable context for a queued UUID."""
        with self._lock:
            return self._runs[run_id].context

    def save(self, state: PipelineState, current_node: str | None) -> None:
        """Use as graph.run(state, on_update=store.save)."""
        self.save_snapshot(RunSnapshot.from_state(state, current_node))

    def save_snapshot(self, snapshot: RunSnapshot) -> None:
        """Store an isolated copy. The caller may retain the snapshot for retries or reporting."""
        snapshot = deepcopy(snapshot)
        run_id = snapshot.context.run_id
        with self._lock:
            previous = self._runs.get(run_id)
            if previous is not None and previous.context.user_id != snapshot.context.user_id:
                raise ValueError("Нельзя изменить владельца запуска")
            self._runs[run_id] = snapshot

    def get(self, run_id: UUID, user_id: str) -> RunSnapshot | None:
        with self._lock:
            snapshot = self._runs.get(run_id)
        if snapshot is None or snapshot.context.user_id != user_id:
            return None
        return deepcopy(snapshot)
