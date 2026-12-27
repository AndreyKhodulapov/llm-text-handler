import asyncio
import json
from threading import get_ident
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI

from app import main
from app.core.settings import QueueSettings


@pytest.fixture
def startup(monkeypatch, tmp_path, make_classifier):
    for name in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "LLM_CHECK_MODELS", "JUDGE_CHECK_MODELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(main, "load_dotenv", Mock())
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    for key, value in {
        "LLM_BASE_URL": "http://localhost:11434/v1", "LLM_MODEL": "generator", "LLM_API_KEY": "private",
        "JUDGE_MODEL": "judge", "DOCUMENTS_DIR": str(tmp_path / "documents"),
        "PIPELINE_DEBUG": "true", "PIPELINE_LOG_FILE": str(tmp_path / "pipeline.log"),
        "RUN_WORKERS": "3", "RUN_QUEUE_SIZE": "7", "SELF_CHECK_THRESHOLD": "0.6",
    }.items():
        monkeypatch.setenv(key, value)

    calls = Mock()
    calls.load.return_value = make_classifier()
    calls.service.return_value.stop = AsyncMock()
    monkeypatch.setattr(main, "check_llm_models", calls.llm)
    monkeypatch.setattr(main.DocumentClassifier, "load", calls.load)
    monkeypatch.setattr(main, "build_pipeline", calls.graph)
    monkeypatch.setattr(main, "RunService", calls.service)
    return calls


def test_lifespan_starts_once_and_cleans_up_after_error(startup, tmp_path):
    app = FastAPI()
    thread = get_ident()
    threads = []
    startup.load.return_value.classify.side_effect = lambda text: threads.append(get_ident())

    async def serve():
        async with main.lifespan(app):
            assert app.state.run_service is startup.service.return_value
            assert app.state.debug is True
            startup.service.return_value.start.assert_called_once_with()
            startup.service.return_value.stop.assert_not_awaited()
            raise RuntimeError("server failed")

    with pytest.raises(RuntimeError, match="server failed"):
        asyncio.run(serve())

    assert [name for name, _, _ in startup.mock_calls] == [
        "llm", "load", "load().classify", "graph", "service", "service().start", "service().stop",
    ]
    assert len(threads) == 1 and threads[0] != thread
    generator, judge = startup.llm.call_args.args
    assert (generator.model, judge.model) == ("generator", "judge")
    startup.graph.assert_called_once_with(
        startup.load.return_value, generator.create_client, judge_client_factory=judge.create_client, threshold=0.6,
    )
    graph, runs, documents, queue = startup.service.call_args.args
    assert graph is startup.graph.return_value
    assert isinstance(runs, main.RunRepository)
    assert documents.directory == tmp_path / "documents"
    assert list(documents.directory.iterdir()) == []
    assert (tmp_path / "hub").is_dir()
    assert queue == QueueSettings(workers=3, queue_size=7)
    startup.service.return_value.stop.assert_awaited_once_with()
    assert not hasattr(app.state, "run_service")
    log = (tmp_path / "pipeline.log").read_text(encoding="utf-8")
    events = [json.loads(line) for line in log.splitlines()]
    assert [e["event"] for e in events] == [
        "startup", "classifier_loading", "classifier_ready", "ready", "shutdown", "stopped",
    ]
    assert events[3]["workers"] == 3 and events[3]["queue_size"] == 7
    assert "private" not in log


@pytest.mark.parametrize("stage", ["settings", "documents", "hub", "llm", "load", "classify", "graph"])
def test_startup_failure_prevents_serving(startup, stage, monkeypatch, tmp_path):
    app = FastAPI()
    if stage == "settings":
        monkeypatch.setenv("SELF_CHECK_THRESHOLD", "nan")
    elif stage in ("documents", "hub"):
        (tmp_path / stage).touch()
    elif stage == "classify":
        startup.load.return_value.classify.side_effect = ValueError("private")
    else:
        getattr(startup, stage).side_effect = RuntimeError("failed")

    async def serve():
        async with main.lifespan(app):
            pytest.fail("Application must not serve requests")

    with pytest.raises(ValueError if stage == "settings" else RuntimeError):
        asyncio.run(serve())
    if stage in ("settings", "documents", "hub"):
        startup.llm.assert_not_called()
    if stage in ("settings", "documents", "hub", "llm"):
        startup.load.assert_not_called()
    startup.service.assert_not_called()
    assert not hasattr(app.state, "run_service")
    log = (tmp_path / "pipeline.log").read_text(encoding="utf-8")
    events = [json.loads(line) for line in log.splitlines()]
    assert events[-1]["event"] == "error" and events[-1]["outcome"] == "failed"
    assert all(e["event"] != "ready" for e in events) and "private" not in log


def test_service_supports_two_providers(startup, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.example/custom/v1")
    monkeypatch.setenv("JUDGE_BASE_URL", "https://judge.example/v1")
    monkeypatch.setenv("JUDGE_API_KEY", "second-key")
    monkeypatch.setenv("JUDGE_CHECK_MODELS", "false")

    async def serve():
        async with main.lifespan(FastAPI()):
            generator, judge = startup.llm.call_args.args
            assert generator.base_url == "https://api.example/custom/v1"
            assert judge.base_url == "https://judge.example/v1"
            assert generator.check_models and not judge.check_models
            assert judge.api_key == "second-key"

    asyncio.run(serve())
