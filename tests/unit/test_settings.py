from pathlib import Path

import pytest

from app.core.settings import LLMSettings, QueueSettings, documents_dir, pipeline_debug, pipeline_log_file


def test_documents_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("DOCUMENTS_DIR", raising=False)
    assert documents_dir() == Path("documents")
    monkeypatch.setenv("DOCUMENTS_DIR", str(tmp_path))
    assert documents_dir() == tmp_path
    monkeypatch.setenv("DOCUMENTS_DIR", " ")
    with pytest.raises(ValueError, match="DOCUMENTS_DIR"):
        documents_dir()


@pytest.mark.parametrize(("value", "expected"), [
    (None, None), ("", None), ("  ", None), (" logs/pipeline.log ", Path("logs/pipeline.log")),
])
def test_pipeline_log_file(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("PIPELINE_LOG_FILE", raising=False)
    else:
        monkeypatch.setenv("PIPELINE_LOG_FILE", value)
    assert pipeline_log_file() == expected


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("false", False), (" True ", True)])
def test_pipeline_debug(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("PIPELINE_DEBUG", raising=False)
    else:
        monkeypatch.setenv("PIPELINE_DEBUG", value)
    assert pipeline_debug() is expected


def test_pipeline_debug_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("PIPELINE_DEBUG", "invalid")
    with pytest.raises(ValueError, match="PIPELINE_DEBUG"):
        pipeline_debug()


@pytest.fixture
def graph_env(monkeypatch):
    for name in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "LLM_CHECK_MODELS", "JUDGE_CHECK_MODELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("JUDGE_TIMEOUT_SECONDS", raising=False)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]", "host.docker.internal"])
def test_graph_local_hosts(graph_env, monkeypatch, host):
    url = f"http://{host}:11434/v1"
    monkeypatch.setenv("LLM_BASE_URL", url)
    monkeypatch.setenv("JUDGE_BASE_URL", url)
    settings = LLMSettings.from_env(graph=True, local=True)
    assert settings.base_url == settings.judge_from_env().base_url == url


@pytest.mark.parametrize("name", ["LLM_BASE_URL", "JUDGE_BASE_URL"])
@pytest.mark.parametrize("url", [
    "https://host.docker.internal.example/v1", "http://localhost:bad", "file://localhost",
    "http://private@localhost/v1", "http://localhost/v1?token=private",
])
def test_graph_rejects_invalid_urls(graph_env, monkeypatch, name, url):
    monkeypatch.setenv(name, url)
    with pytest.raises(ValueError, match=name) as error:
        LLMSettings.from_env(graph=True, local=True).judge_from_env()
    assert "private" not in str(error.value)


def test_graph_timeout_defaults_inheritance_and_override(graph_env, monkeypatch):
    settings = LLMSettings.from_env(graph=True, local=True)
    assert settings.timeout_seconds == settings.judge_from_env().timeout_seconds == 120
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "75.5")
    settings = LLMSettings.from_env(graph=True, local=True)
    assert settings.timeout_seconds == settings.judge_from_env().timeout_seconds == 75.5
    monkeypatch.setenv("JUDGE_TIMEOUT_SECONDS", "30")
    assert settings.judge_from_env().timeout_seconds == 30
    assert settings.timeout_seconds == 75.5


@pytest.mark.parametrize("name", ["LLM_TIMEOUT_SECONDS", "JUDGE_TIMEOUT_SECONDS"])
@pytest.mark.parametrize("value", ["", "bad", "0", "-1", "inf", "nan"])
def test_graph_timeout_rejects_invalid_values(graph_env, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        LLMSettings.from_env(graph=True, local=True).judge_from_env()


def test_queue_settings(monkeypatch):
    monkeypatch.delenv("RUN_WORKERS", raising=False)
    monkeypatch.delenv("RUN_QUEUE_SIZE", raising=False)
    assert QueueSettings.from_env() == QueueSettings(workers=2, queue_size=100)
    monkeypatch.setenv("RUN_WORKERS", "3")
    monkeypatch.setenv("RUN_QUEUE_SIZE", "8")
    assert QueueSettings.from_env() == QueueSettings(workers=3, queue_size=8)


@pytest.mark.parametrize("name", ["RUN_WORKERS", "RUN_QUEUE_SIZE"])
@pytest.mark.parametrize("value", ["0", "-1", "bad"])
def test_queue_settings_reject_invalid_limits(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        QueueSettings.from_env()


@pytest.mark.parametrize("url", ["https://llm.example/api/v1", "http://inference:8080/v1"])
def test_service_accepts_custom_api_and_inherits_connection(graph_env, monkeypatch, url):
    monkeypatch.setenv("LLM_BASE_URL", url)
    generator = LLMSettings.from_env(graph=True, local=False)
    judge = generator.judge_from_env(local=False)
    assert judge.base_url == generator.base_url == url
    assert judge.api_key == generator.api_key


def test_service_does_not_forward_generator_key(graph_env, monkeypatch):
    monkeypatch.setenv("JUDGE_BASE_URL", "https://judge.example/v1")
    generator = LLMSettings.from_env(graph=True, local=False)
    assert generator.judge_from_env(local=False).api_key == "unused"
    monkeypatch.setenv("JUDGE_API_KEY", "second-key")
    assert generator.judge_from_env(local=False).api_key == "second-key"


@pytest.mark.parametrize("url", [None, "https://", "https://my host", "file://remote", "https://key@api.example"])
def test_service_requires_valid_explicit_endpoint(graph_env, monkeypatch, url):
    if url is None:
        monkeypatch.delenv("LLM_BASE_URL")
    else:
        monkeypatch.setenv("LLM_BASE_URL", url)
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        LLMSettings.from_env(graph=True, local=False)


@pytest.mark.parametrize(("flag", "override", "expected"), [
    (None, None, (True, True)), ("false", None, (False, False)),
    ("false", "true", (False, True)), ("true", "false", (True, False)),
])
def test_service_model_checks(graph_env, monkeypatch, flag, override, expected):
    for name, value in [("LLM_CHECK_MODELS", flag), ("JUDGE_CHECK_MODELS", override)]:
        if value is not None:
            monkeypatch.setenv(name, value)
    generator = LLMSettings.from_env(graph=True, local=False)
    judge = generator.judge_from_env(local=False)
    assert (generator.check_models, judge.check_models) == expected


@pytest.mark.parametrize("name", ["LLM_CHECK_MODELS", "JUDGE_CHECK_MODELS"])
def test_invalid_check_flag(graph_env, monkeypatch, name):
    monkeypatch.setenv(name, "maybe")
    with pytest.raises(ValueError, match=name):
        LLMSettings.from_env(graph=True, local=False).judge_from_env(local=False)
