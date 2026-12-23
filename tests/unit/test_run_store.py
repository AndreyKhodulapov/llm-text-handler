from uuid import uuid4

from graph import StepTrace
from run_store import RunStore
from schemas import StructuredTextResult
from state import PipelineState, RunContext


def test_running_snapshot_is_isolated_from_state_and_readers():
    context = RunContext(user_id="owner")
    state = PipelineState("Source", context=context)
    state.result = StructuredTextResult(
        summary="Summary", category="meeting", sentiment="neutral",
        key_points=["first", "second", "third"], final_answer="Reply",
    )
    state.history.append(StepTrace("validate", 0, "ok", None, "self_check", "fixed_edge", {"values": [1]}))
    store = RunStore()

    store.save(state, "self_check")
    state.history[0].metadata["values"].append(2)
    state.result.key_points[0] = "changed state"

    snapshot = store.get(context.run_id, user_id="owner")
    assert snapshot.context == context
    assert (snapshot.status, snapshot.current_node, snapshot.stop_reason) == ("running", "self_check", None)
    assert snapshot.error is None
    assert snapshot.history[0].metadata == {"values": [1]}
    assert snapshot.result.key_points[0] == "first"
    assert store.get(context.run_id, user_id="other") is None
    assert store.get(uuid4(), user_id="owner") is None

    snapshot.history[0].metadata["values"].append(3)
    snapshot.result.key_points[0] = "changed snapshot"
    latest = store.get(context.run_id, user_id="owner")
    assert latest.history[0].metadata == {"values": [1]}
    assert latest.result.key_points[0] == "first"
