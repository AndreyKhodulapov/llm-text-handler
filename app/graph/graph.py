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
    transition_reason: Literal["fixed_edge", "conditional_edge", "error"]
    metadata: dict[str, object] = field(default_factory=dict)
    error_type: str | None = None
    error_stage: Literal["operation", "transition"] | None = None


class GraphState(Protocol):
    """An operation can set step_result to describe its changes in the trace."""

    history: list[StepTrace]
    stop_reason: StopReason | None
    step_result: str | None
    step_metadata: dict[str, object]


class PipelineGraph[State: GraphState]:
    """Follow one path through an acyclic graph from START to END."""

    def __init__(self) -> None:
        self._nodes: dict[str, Callable[[State], None]] = {}
        self._edges: dict[str, tuple[str, ...]] = {}
        self._conditions: dict[str, Callable[[State], bool]] = {}

    def add_node(self, name: str, operation: Callable[[State], None]) -> None:
        if not name.strip() or name in (START, END):
            raise ValueError(f"Недопустимое имя узла: {name!r}")
        if name in self._nodes:
            raise ValueError(f"Узел {name!r} уже зарегистрирован")
        self._nodes[name] = operation

    def add_edge(self, source: str, target: str) -> None:
        self._add_edges(source, (target,))

    def add_conditional_edges(
        self, source: str, condition: Callable[[State], bool], *, if_true: str, if_false: str,
    ) -> None:
        """Evaluate the condition after the source operation succeeds."""
        if source == START:
            raise ValueError("Условный переход требует выполненного узла")
        self._add_edges(source, (if_true, if_false))
        self._conditions[source] = condition

    def _add_edges(self, source: str, targets: tuple[str, ...]) -> None:
        for target in targets:
            if source == END or target == START:
                raise ValueError(f"Недопустимый переход: {source} → {target}")
            if target != END and target not in self._nodes:
                raise ValueError(f"Неизвестный узел: {target}")
        if source != START and source not in self._nodes:
            raise ValueError(f"Неизвестный узел: {source}")
        if source in self._edges:
            raise ValueError(f"Переход из узла {source!r} уже задан")
        self._edges[source] = targets

    def _validate(self) -> None:
        """Check both branches before any operation can have side effects."""
        active: set[str] = set()
        seen: set[str] = set()

        def visit(current: str) -> None:
            if current == END or current in seen:
                return
            if current in active:
                raise ValueError(f"Цикл в графе на узле {current!r}")
            if current not in self._edges:
                raise ValueError(f"Не задан переход из узла {current!r}")
            active.add(current)
            for target in self._edges[current]:
                visit(target)
            active.remove(current)
            seen.add(current)

        visit(START)
        unreachable = self._nodes.keys() - seen
        if unreachable:
            raise ValueError(f"Недостижимые узлы: {', '.join(sorted(unreachable))}")

    def run(
        self,
        state: State,
        *,
        on_update: Callable[[State, str | None], None] | None = None,
        on_step: Callable[[StepTrace], None] | None = None,
    ) -> State:
        """Publish active and final states via on_update and each completed trace via on_step."""
        self._validate()
        state.history = []
        state.stop_reason = None
        name, = self._edges[START]
        while name != END:
            state.step_result = None
            state.step_metadata = {}
            if on_update is not None:
                on_update(state, name)
            error = None
            error_type = None
            stage = "operation"
            start = perf_counter()
            try:
                self._nodes[name](state)
                stage = "transition"
                if name in self._conditions:
                    if_true, if_false = self._edges[name]
                    next_node = if_true if self._conditions[name](state) else if_false
                    reason = "conditional_edge"
                else:
                    next_node, = self._edges[name]
                    reason = "fixed_edge"
            except Exception as exc:
                state.step_result = None
                error_type = type(exc).__name__
                error = f"{error_type}: {exc}"
                next_node = None
                reason = "error"

            state.history.append(StepTrace(
                node=name,
                duration_ms=(perf_counter() - start) * 1000,
                result=None if error else state.step_result or "ok",
                error=error,
                next_node=next_node,
                transition_reason=reason,
                metadata=deepcopy(state.step_metadata),
                error_type=error_type,
                error_stage=stage if error else None,
            ))
            if on_step is not None:
                on_step(state.history[-1])
            if next_node is None:
                state.stop_reason = "error"
                break
            name = next_node
        else:
            state.stop_reason = "completed"
        if on_update is not None:
            on_update(state, None)
        return state
