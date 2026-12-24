from dataclasses import dataclass, field

import pytest

from app.graph.graph import END, START, PipelineGraph, StepTrace, StopReason


@dataclass
class ExampleState:
    follow_branch: bool = False
    history: list[StepTrace] = field(default_factory=list)
    stop_reason: StopReason | None = None
    step_result: str | None = None
    step_metadata: dict[str, object] = field(default_factory=dict)


def test_linear_run_publishes_progress_and_copies_trace_metadata():
    graph = PipelineGraph[ExampleState]()
    metadata = {"values": [1]}

    def first(state):
        state.step_result = "prepared"
        state.step_metadata = metadata

    def second(state):
        assert state.step_result is None
        assert state.step_metadata == {}
        metadata["values"].append(2)

    graph.add_node("first", first)
    graph.add_node("second", second)
    graph.add_edge(START, "first")
    graph.add_edge("first", "second")
    graph.add_edge("second", END)
    updates = []

    def on_update(state, active_node):
        updates.append((active_node, [step.node for step in state.history], state.stop_reason))

    state = ExampleState()
    assert graph.run(state, on_update=on_update) is state
    assert updates == [
        ("first", [], None),
        ("second", ["first"], None),
        (None, ["first", "second"], "completed"),
    ]
    first_step, second_step = state.history
    assert first_step.result == "prepared"
    assert first_step.metadata == {"values": [1]}
    assert second_step.result == "ok"
    assert [step.next_node for step in state.history] == ["second", END]
    for step in state.history:
        assert step.error is None
        assert step.transition_reason == "fixed_edge"
        assert step.duration_ms >= 0


def test_conditional_graph_can_be_reused():
    graph = PipelineGraph[ExampleState]()

    def choose(state):
        state.step_result = "evaluated"

    graph.add_node("choose", choose)
    graph.add_node("branch", lambda state: None)
    graph.add_edge(START, "choose")
    graph.add_conditional_edges(
        "choose", lambda state: state.follow_branch and state.step_result == "evaluated",
        if_true="branch", if_false=END,
    )
    graph.add_edge("branch", END)

    first = graph.run(ExampleState(follow_branch=True))
    previous_history = first.history
    assert [step.node for step in previous_history] == ["choose", "branch"]
    assert previous_history[0].next_node == "branch"
    second = graph.run(ExampleState())
    assert [step.node for step in second.history] == ["choose"]

    first.follow_branch = False
    graph.run(first)
    assert [step.node for step in first.history] == ["choose"]
    assert first.history is not previous_history
    for state in (first, second):
        assert state.stop_reason == "completed"
        assert state.history[0].next_node == END
        assert state.history[0].transition_reason == "conditional_edge"


@pytest.mark.parametrize("failure", ["operation", "condition"])
def test_runtime_failure_is_traced_and_reported(failure):
    graph = PipelineGraph[ExampleState]()

    def fail():
        raise RuntimeError("test failure")

    def operation(state):
        state.step_result = "in progress"
        state.step_metadata["attempt"] = 1
        if failure == "operation":
            fail()

    def condition(state):
        fail()

    def unreachable_operation(state):
        pytest.fail("Execution continued after the error")

    graph.add_node("work", operation)
    graph.add_node("next", unreachable_operation)
    graph.add_edge(START, "work")
    graph.add_conditional_edges("work", condition, if_true="next", if_false=END)
    graph.add_edge("next", END)
    updates = []
    state = graph.run(ExampleState(), on_update=lambda s, node: updates.append((node, s.stop_reason)))

    assert updates == [("work", None), (None, "error")]
    (step,) = state.history
    assert step.node == "work"
    assert step.error == "RuntimeError: test failure"
    assert step.error_type == "RuntimeError"
    assert step.error_stage == ("operation" if failure == "operation" else "transition")
    assert step.result is None
    assert step.next_node is None
    assert step.transition_reason == "error"
    assert step.metadata == {"attempt": 1}


@pytest.mark.parametrize("name", ["", " ", START, END])
def test_reserved_and_blank_node_names_are_rejected(name):
    with pytest.raises(ValueError, match="Недопустимое имя"):
        PipelineGraph[ExampleState]().add_node(name, lambda state: None)


def test_duplicate_nodes_and_edges_are_rejected():
    graph = PipelineGraph[ExampleState]()
    graph.add_node("work", lambda state: None)
    with pytest.raises(ValueError, match="уже зарегистрирован"):
        graph.add_node("work", lambda state: None)
    graph.add_edge(START, "work")
    with pytest.raises(ValueError, match="уже задан"):
        graph.add_edge(START, END)


@pytest.mark.parametrize(("source", "target"), [("missing", END), (START, "missing")])
def test_edges_to_or_from_unknown_nodes_are_rejected(source, target):
    with pytest.raises(ValueError, match="Неизвестный узел: missing"):
        PipelineGraph[ExampleState]().add_edge(source, target)


@pytest.mark.parametrize(("source", "target"), [(END, "work"), ("work", START)])
def test_invalid_edge_direction_is_rejected(source, target):
    graph = PipelineGraph[ExampleState]()
    graph.add_node("work", lambda state: None)
    with pytest.raises(ValueError, match="Недопустимый переход"):
        graph.add_edge(source, target)


def test_start_cannot_have_conditional_edges():
    graph = PipelineGraph[ExampleState]()
    with pytest.raises(ValueError, match="требует выполненного узла"):
        graph.add_conditional_edges(START, lambda state: True, if_true=END, if_false=END)


@pytest.mark.parametrize(("invalid", "message"), [
    ("unreachable", "Недостижимые узлы: branch"),
    ("missing_edge", "Не задан переход из узла 'branch'"),
    ("cycle", "Цикл в графе"),
])
def test_invalid_graph_is_rejected_before_any_side_effect(invalid, message):
    graph = PipelineGraph[ExampleState]()

    def unexpected(*args):
        pytest.fail("Invalid graph caused a side effect")

    graph.add_node("work", unexpected)
    graph.add_node("branch", unexpected)
    graph.add_edge(START, "work")
    if invalid == "unreachable":
        graph.add_edge("work", END)
        graph.add_edge("branch", END)
    else:
        graph.add_conditional_edges("work", lambda state: False, if_true="branch", if_false=END)
        if invalid == "cycle":
            graph.add_edge("branch", "work")

    with pytest.raises(ValueError, match=message):
        graph.run(ExampleState(), on_update=unexpected)
