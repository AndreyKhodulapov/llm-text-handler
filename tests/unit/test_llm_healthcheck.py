from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from httpx import Request
from openai import APITimeoutError

from app.core.settings import LLMSettings
from app.models.llm_healthcheck import check_llm_models


@pytest.fixture
def settings():
    return LLMSettings(
        api_key="private", base_url="http://localhost:11434/v1", model="qwen3:4b",
        reasoning_effort=None, generation=None,
    )


@pytest.fixture
def sdk(monkeypatch):
    factory = MagicMock()
    client = factory.return_value.__enter__.return_value
    client.models.list.return_value.data = [SimpleNamespace(id="qwen3:4b"), SimpleNamespace(id="judge:latest")]
    monkeypatch.setattr("app.models.llm_healthcheck.OpenAI", factory)
    return factory


def test_check_shared_endpoint_once(settings, sdk):
    check_llm_models(settings, replace(settings, base_url=settings.base_url + "/", model="judge:latest"))
    sdk.assert_called_once_with(base_url=settings.base_url, api_key=settings.api_key, timeout=5, max_retries=0)
    sdk.return_value.__enter__.return_value.models.list.assert_called_once_with()
    sdk.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("changes", [{"base_url": "http://localhost:1234/v1"}, {"api_key": "judge-key"}])
def test_check_distinct_connections(settings, sdk, changes):
    judge = replace(settings, timeout_seconds=2, **changes)
    check_llm_models(settings, judge)
    assert sdk.call_count == 2
    sdk.assert_called_with(base_url=judge.base_url, api_key=judge.api_key, timeout=2, max_retries=0)


@pytest.mark.parametrize("role", ["LLM", "JUDGE"])
def test_missing_model(settings, sdk, role):
    missing = replace(settings, model="missing")
    generator, judge = (missing, settings) if role == "LLM" else (settings, missing)
    with pytest.raises(RuntimeError, match=f"{role}_MODEL=missing"):
        check_llm_models(generator, judge)


@pytest.mark.parametrize("problem", ["timeout", "http", "connection"])
def test_llm_failure(settings, sdk, api_error, problem):
    error, reason = {
        "timeout": (APITimeoutError(request=Request("GET", settings.base_url)), "таймаут"),
        "http": (api_error(503), "HTTP 503"),
        "connection": (ConnectionError("private"), "ConnectionError"),
    }[problem]
    sdk.return_value.__enter__.return_value.models.list.side_effect = error
    with pytest.raises(RuntimeError, match=reason) as failure:
        check_llm_models(settings, settings)
    assert "private" not in str(failure.value).lower()
    sdk.return_value.__exit__.assert_called_once()


def test_no_implicit_suffix(settings, sdk):
    with pytest.raises(RuntimeError, match="JUDGE_MODEL=judge"):
        check_llm_models(settings, replace(settings, model="judge"))


def test_no_model_list_calls_when_disabled(settings, sdk, caplog):
    disabled = replace(settings, check_models=False)
    with caplog.at_level("INFO"):
        check_llm_models(disabled, disabled)
    sdk.assert_not_called()
    assert [(r.getMessage(), r.fields["role"]) for r in caplog.records] == [
        ("llm_check_skipped", "LLM"), ("llm_check_skipped", "JUDGE"),
    ]


@pytest.mark.parametrize("skip_generator", [True, False])
def test_skip_only_one_role(settings, sdk, skip_generator):
    disabled = replace(settings, base_url="https://other.example/v1", model="not-listed", check_models=False)
    generator, judge = (disabled, settings) if skip_generator else (settings, disabled)
    check_llm_models(generator, judge)
    sdk.assert_called_once_with(base_url=settings.base_url, api_key=settings.api_key, timeout=5, max_retries=0)
