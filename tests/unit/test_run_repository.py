from uuid import uuid4

import pytest

from app.graph.graph import StepTrace
from app.graph.schemas import StructuredTextResult
from app.graph.state import PipelineState, RunContext, RunSnapshot
from app.repositories.run_repository import RunRepository


def test_queued_snapshot_has_no_public_result():
    context = RunContext(user_id="owner")
    runs = RunRepository()
    runs.register(context)
    assert runs.get_context(context.run_id) == context
    assert runs.get(context.run_id, "other") is None
    snapshot = runs.get(context.run_id, "owner")
    assert snapshot == RunSnapshot(context, "queued", None, (), None, None, None)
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
    store = RunRepository()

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
    store = RunRepository()
    written = RunSnapshot.from_state(state, None)
    store.save_snapshot(written)
    state.result.key_points[0] = "changed state"
    assert written.result.key_points[0] == "first"
    written.result.key_points[0] = "changed writer"

    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.to_response().response.key_points[0] == "first"
    snapshot.result.key_points[0] = "changed snapshot"
    latest = store.get(state.context.run_id, state.context.user_id)
    assert latest.result.key_points[0] == "first"


def test_failure_reason_only_describes_the_terminal_step():
    state = PipelineState("Private source", stop_reason="error")
    state.history = [
        StepTrace("judge", 1, "FAIL", None, "build_fallback", "conditional_edge",
                  {"error_kind": "judge_rejected", "issues": ["Private issue"]}),
        StepTrace("build_fallback", 2, None, "ValueError: Private error", None, "error"),
    ]
    store = RunRepository()
    store.save(state, None)
    snapshot = store.get(state.context.run_id, state.context.user_id)
    assert snapshot.failure_reason == "execution_error"
    assert snapshot.to_response(debug=True).model_dump() == {
        "status": "PENDING", "response": None,
        "message_for_user": "Ваш запрос в обработке [stage=build_fallback, status=failed]",
    }


def test_rollback_only_removes_queued_runs():
    context = RunContext()
    runs = RunRepository()
    runs.register(context)
    with pytest.raises(ValueError):
        runs.register(context)
    runs.remove_queued(context.run_id)
    assert runs.get(context.run_id, context.user_id) is None

    runs.register(context)
    runs.save(PipelineState("Text", context=context), "extract")
    runs.remove_queued(context.run_id)
    assert runs.get(context.run_id, context.user_id).status == "running"
