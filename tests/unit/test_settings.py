from pathlib import Path

import pytest

from app.core.settings import LLMSettings, QueueSettings, pipeline_debug, pipeline_log_file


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
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "test")
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("JUDGE_TIMEOUT_SECONDS", raising=False)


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
