import json
from unittest.mock import Mock, call

import pytest

from app.core.errors import RunStoreUnavailableError
from app.graph.executor import execute_graph
from app.graph.graph import PipelineGraph, StepTrace
from app.graph.schemas import StructuredTextResult
from app.graph.state import PipelineState
from app.repositories.run_repository import RunRepository


@pytest.mark.parametrize("success", [True, False])
def test_retries_only_the_terminal_write(monkeypatch, caplog, generator_payload, labels, success):
    state = PipelineState("Private source")
    graph = Mock(spec=PipelineGraph)
    store = Mock(spec=RunRepository)
    sleep = Mock()
    monkeypatch.setattr("app.graph.executor.sleep", sleep)
    unavailable = RunStoreUnavailableError("Private error")
    store.save_snapshot.side_effect = [None, unavailable, unavailable, unavailable, unavailable, None]

    def run(current, *, on_update, on_step):
        on_update(current, "generate")
        if success:
            current.result = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
            current.stop_reason = "completed"
        else:
            current.history.append(StepTrace("generate", 1, None, "Private failure", None, "error"))
            current.stop_reason = "error"
        on_update(current, None)

    graph.run.side_effect = run
    snapshot = execute_graph(graph, state, store)

    graph.run.assert_called_once()
    store.get.assert_not_called()
    progress, *writes = [item.args[0] for item in store.save_snapshot.call_args_list]
    assert progress.status == "running" and progress.current_node == "generate"
    assert len(writes) == 5 and all(item is snapshot for item in writes)
    assert sleep.call_args_list == [call(1), call(2), call(4), call(4)]
    retries = [r.fields for r in caplog.records if r.getMessage() == "snapshot_retry"]
    assert [r["retry_delay_seconds"] for r in retries] == [1, 2, 4, 4]
    assert all(r["run_id"] == state.context.run_id for r in retries)
    assert "Private" not in caplog.text + repr(retries)
    assert snapshot.status == ("succeeded" if success else "failed")
    assert snapshot.to_response().status == ("DONE" if success else "PENDING")
    assert snapshot.to_response().response == state.result
    assert state.on_attempt is None


def test_permanent_write_failure_does_not_retry_or_publish(monkeypatch, caplog):
    state = PipelineState("Private source")
    graph = Mock(spec=PipelineGraph)
    store = Mock(spec=RunRepository)
    sleep = Mock()
    monkeypatch.setattr("app.graph.executor.sleep", sleep)
    store.save_snapshot.side_effect = ValueError("Private failure")

    def run(current, *, on_update, on_step):
        on_update(current, "extract")
        pytest.fail("A failed initial save must stop the graph")

    graph.run.side_effect = run
    snapshot = execute_graph(graph, state, store)

    assert [item.args[0].status for item in store.save_snapshot.call_args_list] == ["running", "failed"]
    sleep.assert_not_called()
    assert snapshot.status == "failed" and snapshot.current_node == "snapshot_save"
    assert snapshot.to_response().response is None
    failure, = [r.fields for r in caplog.records if r.getMessage() == "snapshot_failed"]
    assert failure == {"run_id": state.context.run_id, "error_type": "ValueError"}
    assert "Private" not in caplog.text + repr(failure)
