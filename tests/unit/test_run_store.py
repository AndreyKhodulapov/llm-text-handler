from uuid import uuid4

from graph import StepTrace
from run_store import RunStore
from schemas import StructuredTextResult
from state import PipelineState, RunContext, RunSnapshot


def test_queued_snapshot_has_no_public_result():
    snapshot = RunSnapshot(RunContext(), "queued", None, (), None, None, None)
    assert snapshot.to_response().model_dump() == {
        "status": "PENDING", "message_for_user": "Ваш запрос в обработке", "response": None,
    }
    assert snapshot.to_response(debug=True).message_for_user == "Ваш запрос в обработке [stage=queued, status=queued]"


def test_running_snapshot_is_isolated_from_state_and_readers():
    context = RunContext(user_id="owner")
    state = PipelineState("Source", context=context)
    state.candidate = StructuredTextResult(
        summary="Summary", category="meeting", sentiment="neutral",
        key_points=["first", "second", "third"], final_answer="Reply",
    )
    state.history.append(StepTrace("validate", 0, "ok", None, "self_check", "fixed_edge", {"values": [1]}))
    store = RunStore()

    store.save(state, "self_check")
    state.history[0].metadata["values"].append(2)

    snapshot = store.get(context.run_id, user_id="owner")
    assert snapshot.context == context
    assert (snapshot.status, snapshot.current_node, snapshot.stop_reason) == ("running", "self_check", None)
    assert snapshot.error is None
    assert snapshot.history[0].metadata == {"values": [1]}
    assert snapshot.result is None
    assert snapshot.to_response().model_dump() == {
        "status": "PENDING", "message_for_user": "Ваш запрос в обработке", "response": None,
    }
    assert snapshot.to_response(debug=True).model_dump() == {
        "status": "PENDING", "message_for_user": "Ваш запрос в обработке [stage=self_check, status=running]",
        "response": None,
    }
    assert store.get(context.run_id, user_id="other") is None
    assert store.get(uuid4(), user_id="owner") is None

    snapshot.history[0].metadata["values"].append(3)
    latest = store.get(context.run_id, user_id="owner")
    assert latest.history[0].metadata == {"values": [1]}


def test_accepted_result_is_isolated_from_state_and_readers():
    state = PipelineState("Source", stop_reason="completed")
    state.result = StructuredTextResult(
        summary="Summary", category="meeting", sentiment="neutral",
        key_points=["first", "second", "third"], final_answer="Reply",
    )
    store = RunStore()
    store.save(state, None)
    state.result.key_points[0] = "changed state"

    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.to_response().response.key_points[0] == "first"
    snapshot.result.key_points[0] = "changed snapshot"
    latest = store.get(state.context.run_id, state.context.user_id)
    assert latest.result.key_points[0] == "first"
