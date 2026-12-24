import asyncio
from threading import Event, Lock, get_ident
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.core.errors import EmptyInputError, EmptyUserNameError, RunServiceUnavailableError, RunStoreUnavailableError
from app.core.settings import QueueSettings
from app.repositories.document_repository import DocumentRepository
from app.repositories.run_repository import RunRepository
from app.services.run_service import RunService


@pytest.fixture
def runs():
    return Mock(spec_set=RunRepository)


@pytest.fixture
def documents():
    return Mock(spec_set=DocumentRepository)


@pytest.fixture
def service(runs, documents):
    return RunService(Mock(), runs, documents, QueueSettings(workers=1, queue_size=1))


@pytest.mark.parametrize(("name", "text", "error"), [
    (" ", "text", EmptyUserNameError), ("user", "\n", EmptyInputError), ("user", "", EmptyInputError),
    ("user", "text", RunServiceUnavailableError),
])
def test_rejection_before_writing(service, runs, documents, name, text, error):
    with pytest.raises(error):
        asyncio.run(service.submit(name, text))
    documents.save.assert_not_called()
    runs.register.assert_not_called()


def test_lookup_passes_owner_and_propagates_read_errors(service, runs):
    run_id = uuid4()
    runs.get.side_effect = [None, RunStoreUnavailableError()]
    assert service.get("other", run_id) is None
    runs.get.assert_called_once_with(run_id, user_id="other")
    with pytest.raises(RunStoreUnavailableError):
        service.get("owner", run_id)
    runs.save_snapshot.assert_not_called()


@pytest.mark.parametrize("failure", ["save", "register", "put"])
def test_submission_rollback(service, runs, documents, failure, monkeypatch):
    def fail(*args):
        raise OSError("failure")

    if failure == "save":
        documents.save.side_effect = fail
    elif failure == "register":
        runs.register.side_effect = fail
    else:
        monkeypatch.setattr(service._queue, "put_nowait", fail)

    async def submit():
        service.start()
        with pytest.raises(OSError):
            await service.submit("owner", "Text")
        await service.stop()

    asyncio.run(submit())
    context = documents.save.call_args.args[0]
    if failure == "save":
        runs.register.assert_not_called()
        documents.delete.assert_not_called()
    else:
        documents.delete.assert_called_once_with(context.run_id)
    if failure == "put":
        runs.remove_queued.assert_called_once_with(context.run_id)
    else:
        runs.remove_queued.assert_not_called()
    runs.get_context.assert_not_called()


@pytest.mark.parametrize("cancel", [True, False])
def test_pending_write_reserves_capacity_and_shutdown_waits_for_it(service, runs, documents, monkeypatch, cancel):
    process = Mock()
    monkeypatch.setattr("app.services.worker.process_run", process)
    writing, release = Event(), Event()

    def write(context, text):
        writing.set()
        assert release.wait(5)

    documents.save.side_effect = write

    async def run():
        service.start()
        submission = asyncio.create_task(service.submit("owner", "  Text\n"))
        try:
            assert await asyncio.to_thread(writing.wait, 5)
            with pytest.raises(RunServiceUnavailableError, match="заполнена"):
                await service.submit("other", "Text")
            if cancel:
                submission.cancel()
            stopping = asyncio.create_task(service.stop())
            await asyncio.sleep(0)
            assert not stopping.done()
            with pytest.raises(RunServiceUnavailableError, match="остановлен"):
                await service.submit("other", "Text")
        finally:
            release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await submission
            documents.delete.assert_called_once_with(documents.save.call_args.args[0].run_id)
            runs.register.assert_not_called()
            process.assert_not_called()
        else:
            context = await submission
            assert context.user_id == "owner" and context.run_id.version == 4
            documents.save.assert_called_once_with(context, "  Text\n")
            runs.register.assert_called_once_with(context)
        await stopping
        if not cancel:
            assert process.call_count == 1 and process.call_args.args[0] == context.run_id
            documents.delete.assert_not_called()

    asyncio.run(run())


def test_two_workers_and_one_waiting_slot(runs, documents, monkeypatch):
    service = RunService(Mock(), runs, documents, QueueSettings(queue_size=1))
    started, release = Event(), Event()
    lock = Lock()
    processed = []
    threads = set()

    def process(run_id, *args):
        with lock:
            processed.append(run_id)
            threads.add(get_ident())
            started.set()
        release.wait(5)

    monkeypatch.setattr("app.services.worker.process_run", process)

    async def run():
        service.start()
        try:
            with pytest.raises(RuntimeError, match="уже запущены"):
                service.start()
            active = []
            for _ in range(2):
                started.clear()
                active.append(await service.submit("user", "Text"))
                assert await asyncio.to_thread(started.wait, 5)

            queued = await service.submit("user", "Waiting")
            with pytest.raises(RunServiceUnavailableError, match="заполнена"):
                await service.submit("user", "Excess")
            assert processed == [item.run_id for item in active]
            assert len(threads) == 2 and get_ident() not in threads
            assert documents.save.call_count == runs.register.call_count == 3
        finally:
            release.set()
            await service.stop()
        assert processed[-1] == queued.run_id

    asyncio.run(run())
