import asyncio
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.core.errors import RunStoreUnavailableError
from app.graph.state import RunContext
from app.repositories.document_repository import DocumentRepository
from app.repositories.run_repository import RunRepository
from app.services.worker import process_run, run_worker


def test_read_document_and_execute_with_original_context(monkeypatch):
    context = RunContext(user_id="owner")
    runs = Mock(spec_set=RunRepository)
    runs.get_context.return_value = context
    documents = Mock(spec_set=DocumentRepository)
    documents.read.return_value = "  Source\n"
    graph, execute = Mock(), Mock()
    monkeypatch.setattr("app.services.worker.execute_graph", execute)

    process_run(context.run_id, graph, runs, documents)

    runs.get_context.assert_called_once_with(context.run_id)
    reading = runs.save_snapshot.call_args.args[0]
    assert (reading.status, reading.current_node, reading.context) == ("running", "read_document", context)
    documents.read.assert_called_once_with(context)
    state = execute.call_args.args[1]
    execute.assert_called_once_with(graph, state, runs)
    assert state.context == context and state.text == "  Source\n" and state.history == []


@pytest.mark.parametrize("error", [FileNotFoundError, ValueError])
def test_read_failure_before_first_node_retries_only_failed_snapshot(monkeypatch, caplog, error):
    context = RunContext()
    runs = Mock(spec_set=RunRepository)
    runs.get_context.return_value = context
    runs.save_snapshot.side_effect = [None, RunStoreUnavailableError(), None]
    documents = Mock(spec_set=DocumentRepository)
    documents.read.side_effect = error("Private text")
    graph = Mock()
    monkeypatch.setattr("app.graph.executor.sleep", Mock())

    process_run(context.run_id, graph, runs, documents)

    graph.run.assert_not_called()
    documents.read.assert_called_once_with(context)
    running, failed, retry = [call.args[0] for call in runs.save_snapshot.call_args_list]
    assert running.status == "running"
    assert failed is retry and failed.context == context and failed.history == ()
    assert failed.status == "failed" and failed.error == error.__name__
    public = failed.to_response()
    assert public.status == "FAILED" and public.response is None
    assert public.message_for_user == "Не удалось обработать документ"
    finished, = [r.fields for r in caplog.records if r.getMessage() == "run_finished"]
    assert finished["public_status"] == public.status and finished["stage"] == "read_document"
    assert finished["run_id"] == context.run_id and finished["error_type"] == error.__name__
    assert "Private text" not in caplog.text + repr(finished)


def test_worker_continues_after_unexpected_error(monkeypatch, caplog):
    first, second = uuid4(), uuid4()
    process = Mock(side_effect=[RuntimeError("Private error"), None])
    monkeypatch.setattr("app.services.worker.process_run", process)

    async def run():
        queue = asyncio.Queue()
        queue.put_nowait(first)
        queue.put_nowait(second)
        worker = asyncio.create_task(run_worker(queue, Mock(), Mock(), Mock()))
        await asyncio.wait_for(queue.join(), timeout=5)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker

    asyncio.run(run())
    assert [call.args[0] for call in process.call_args_list] == [first, second]
    failure, = [r.fields for r in caplog.records if r.getMessage() == "worker_error"]
    assert failure == {"run_id": first, "error_type": "RuntimeError"}
    assert "Private error" not in caplog.text + repr(failure)
