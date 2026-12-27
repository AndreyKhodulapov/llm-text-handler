import asyncio
import json
from threading import Event
from unittest.mock import Mock, patch
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

from app import main
from app.core.errors import RunStoreUnavailableError
from app.graph.graph import PipelineGraph
from app.repositories.run_repository import RunRepository


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def store(monkeypatch):
    repository = RunRepository()
    monkeypatch.setattr(main, "RunRepository", lambda: repository)
    return repository


@pytest.fixture
async def client(monkeypatch, tmp_path, store, make_classifier, make_client, generator_payload):
    monkeypatch.setattr(main, "load_dotenv", Mock())
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    for key, value in {
        "DOCUMENTS_DIR": str(tmp_path / "documents"), "PIPELINE_LOG_FILE": str(tmp_path / "pipeline.log"),
        "LLM_BASE_URL": "http://localhost:11434/v1", "LLM_MODEL": "generator", "LLM_API_KEY": "unused",
        "JUDGE_BASE_URL": "http://localhost:11434/v1", "JUDGE_MODEL": "judge", "JUDGE_API_KEY": "unused",
        "RUN_WORKERS": "1", "RUN_QUEUE_SIZE": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(main, "check_llm_models", Mock())
    monkeypatch.setattr(main.DocumentClassifier, "load", Mock(return_value=make_classifier()))
    generator = make_client(json.dumps(generator_payload))
    judge = make_client('{"verdict":"PASS","issues":[]}')
    clients = {"generator": generator, "judge": judge}
    monkeypatch.setattr(main.LLMSettings, "create_client", lambda self: clients[self.model])

    with patch.object(PipelineGraph, "run", autospec=True, side_effect=PipelineGraph.run) as run:
        async with main.app.router.lifespan_context(main.app):
            async with AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test") as client:
                yield client
        run.assert_called_once()
        generator.complete.assert_called_once()
        judge.complete.assert_called_once()
        log = (tmp_path / "pipeline.log").read_text(encoding="utf-8")
        events = [json.loads(line) for line in log.splitlines()]
        queued, = [e for e in events if e["event"] == "run_queued"]
        finished, = [e for e in events if e["event"] == "run_finished"]
        assert queued["run_id"] == finished["run_id"]


async def submit(client, source_text):
    response = await client.post("/v1/run", data={"user_name": "owner", "text": source_text})
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    return UUID(response.json()["run_id"])


@pytest.mark.anyio
async def test_retry_final_write_without_replaying_graph(client, store, source_text, generator_payload, monkeypatch):
    retrying, recover, saved = Event(), Event(), Event()
    save = store.save_snapshot
    attempts = []

    def write(snapshot):
        if snapshot.status == "succeeded":
            attempts.append(snapshot)
            if not recover.is_set():
                raise RunStoreUnavailableError()
        save(snapshot)
        if snapshot.status == "succeeded":
            saved.set()

    def wait_for_recovery(delay):
        retrying.set()
        assert recover.wait(10)

    monkeypatch.setattr(store, "save_snapshot", write)
    monkeypatch.setattr("app.graph.executor.sleep", wait_for_recovery)
    try:
        run_id = await submit(client, source_text)
        assert await asyncio.to_thread(retrying.wait, 10)
        response = await client.get(f"/v1/request/owner/{run_id}")
        assert response.status_code == 200
        pending = response.json()
        assert pending["status"] == "PENDING" and pending["response"] is None
        assert pending["message_for_user"] == "Ваш запрос в обработке"
    finally:
        recover.set()

    assert await asyncio.to_thread(saved.wait, 10)
    response = await client.get(f"/v1/request/owner/{run_id}")
    assert response.status_code == 200
    assert len(attempts) == 2 and attempts[0] is attempts[1]
    assert store.get(run_id, "owner") == attempts[0]
    assert response.json()["status"] == "DONE"
    assert response.json()["response"]["final_answer"] == generator_payload["helpful_response"]
    assert response.json() == attempts[0].to_response().model_dump()
    repeated = await client.get(f"/v1/request/owner/{run_id}")
    assert repeated.status_code == 200 and repeated.json() == response.json()


@pytest.mark.anyio
async def test_read_outage_preserves_saved_result(client, store, source_text, monkeypatch, tmp_path):
    saved = Event()
    save = store.save_snapshot

    def write(snapshot):
        save(snapshot)
        if snapshot.status == "succeeded":
            saved.set()

    writes = Mock(side_effect=write)
    monkeypatch.setattr(store, "save_snapshot", writes)
    run_id = await submit(client, source_text)
    assert await asyncio.to_thread(saved.wait, 10)
    original = store.get(run_id, "owner")
    assert original.status == "succeeded" and original.result is not None
    before = writes.call_count
    with patch.object(store, "get", side_effect=RunStoreUnavailableError("private")):
        response = await client.get(f"/v1/request/owner/{run_id}")
        assert response.status_code == 503
        assert response.json() == {"detail": "Не удалось выполнить запрос. Попробуйте позже."}
        log = (tmp_path / "pipeline.log").read_text(encoding="utf-8")
        events = [json.loads(line) for line in log.splitlines()]
        error, = [e for e in events if e["event"] == "http_error"]
        assert error["request_id"] == response.headers["X-Request-ID"] and error["status_code"] == 503
        assert error["route"].endswith("/request/{user_name}/{run_id}")
        queued, = [e for e in events if e["event"] == "run_queued"]
        assert queued["run_id"] == str(run_id)

    response = await client.get(f"/v1/request/owner/{run_id}")
    assert response.status_code == 200
    assert response.json()["status"] == "DONE"
    assert response.json() == original.to_response().model_dump()
    assert store.get(run_id, "owner") == original
    assert writes.call_count == before
