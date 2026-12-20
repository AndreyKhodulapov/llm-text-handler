from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal, Protocol

START = "START"
END = "END"
type StopReason = Literal["completed", "error"]


@dataclass(frozen=True)
class StepTrace:
    node: str
    duration_ms: float
    result: str | None
    error: str | None
    next_node: str | None
    transition_reason: Literal["fixed_edge", "error"]
    metadata: dict[str, object] = field(default_factory=dict)


class GraphState(Protocol):
    """An operation can set step_result to describe its changes in the trace."""

    history: list[StepTrace]
    stop_reason: StopReason | None
    step_result: str | None
    step_metadata: dict[str, object]


class PipelineGraph[State: GraphState]:
    """Run registered operations in a single chain from START to END."""

    def __init__(self) -> None:
        self._nodes: dict[str, Callable[[State], None]] = {}
        self._edges: dict[str, str] = {}

    def add_node(self, name: str, operation: Callable[[State], None]) -> None:
        if not name.strip() or name in (START, END):
            raise ValueError(f"Недопустимое имя узла: {name!r}")
        if name in self._nodes:
            raise ValueError(f"Узел {name!r} уже зарегистрирован")
        self._nodes[name] = operation

    def add_edge(self, source: str, target: str) -> None:
        if source == END or target == START:
            raise ValueError(f"Недопустимый переход: {source} → {target}")
        if source != START and source not in self._nodes:
            raise ValueError(f"Неизвестный узел: {source}")
        if target != END and target not in self._nodes:
            raise ValueError(f"Неизвестный узел: {target}")
        if source in self._edges:
            raise ValueError(f"Переход из узла {source!r} уже задан")
        self._edges[source] = target

    def _route(self) -> list[str]:
        """Validate the entire chain before any operation can have side effects."""
        route: list[str] = []
        seen: set[str] = set()
        current = START
        while current != END:
            if current not in self._edges:
                raise ValueError(f"Не задан переход из узла {current!r}")
            current = self._edges[current]
            if current in seen:
                raise ValueError(f"Цикл в графе на узле {current!r}")
            if current != END:
                seen.add(current)
                route.append(current)

        unreachable = self._nodes.keys() - seen
        if unreachable:
            raise ValueError(f"Недостижимые узлы: {', '.join(sorted(unreachable))}")
        return route

    def run(
        self,
        state: State,
        *,
        on_update: Callable[[State, str | None], None] | None = None,
    ) -> State:
        """Report the active node before each operation and the final state on exit."""
        route = self._route()
        state.history = []
        state.stop_reason = None
        for name in route:
            state.step_result = None
            state.step_metadata = {}
            if on_update is not None:
                on_update(state, name)
            error = None
            start = perf_counter()
            try:
                self._nodes[name](state)
            except Exception as exc:
                state.step_result = None
                error = f"{type(exc).__name__}: {exc}"

            state.history.append(StepTrace(
                node=name,
                duration_ms=(perf_counter() - start) * 1000,
                result=None if error else state.step_result or "ok",
                error=error,
                next_node=None if error else self._edges[name],
                transition_reason="error" if error else "fixed_edge",
                metadata=deepcopy(state.step_metadata),
            ))
            if error is not None:
                state.stop_reason = "error"
                break
        else:
            state.stop_reason = "completed"
        if on_update is not None:
            on_update(state, None)
        return state
