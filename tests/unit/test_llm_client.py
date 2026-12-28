from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from httpx import Request
from openai import APIConnectionError, APIError, APIStatusError

from app.core.errors import ModelResponseError
from app.models.llm_client import LLMClient, complete_with_retry


@pytest.mark.parametrize("choices", [
    {"unexpected": "Private"},
    [None],
    [SimpleNamespace(finish_reason="stop")],
    [SimpleNamespace(message=None)],
    [SimpleNamespace(message=SimpleNamespace())],
    [SimpleNamespace(message=SimpleNamespace(content=[]))],
    [SimpleNamespace(message=SimpleNamespace(content={"text": "Private"}))],
], ids=["not-list", "null-choice", "missing-message", "null-message", "missing-content", "list", "object"])
def test_malformed_completion_is_a_model_error(monkeypatch, choices):
    sdk = Mock()
    create = sdk.return_value.chat.completions.create
    create.return_value = SimpleNamespace(choices=choices)
    monkeypatch.setattr("app.models.llm_client.OpenAI", sdk)
    client = LLMClient(api_key="test-key", base_url="http://localhost:11434/v1", model="test-model")

    with pytest.raises(ModelResponseError) as error:
        client.complete("Instructions", "Input")

    assert error.value.reason == "malformed_response"
    assert client.raw_response is None
    assert "Private" not in str(error.value)
    create.assert_called_once()


@pytest.mark.parametrize(("content", "finish_reason", "has_choices", "reason", "message"), [
    (None, "stop", False, "no_choices", "Модель не вернула ответ"),
    (None, "stop", True, "empty_response", "Модель вернула пустой ответ"),
    ("   ", "stop", True, "empty_response", "Модель вернула пустой ответ"),
    ('{"summary":', "length", True, "truncated_response", "Ответ модели был обрезан"),
    ("", "length", True, "truncated_response", "Ответ модели был обрезан"),
])
def test_client_raises_on_incomplete_response(
    monkeypatch, make_completion, content, finish_reason, has_choices, reason, message,
):
    completion = make_completion(content, finish_reason=finish_reason)
    completion.usage = Mock()
    completion.usage.model_dump.return_value = {"prompt_tokens": 11, "completion_tokens": 5}
    completion.usage.completion_tokens_details.reasoning_tokens = 3
    if not has_choices:
        completion.choices = []
    sdk = Mock()
    create = sdk.return_value.chat.completions.create
    create.return_value = completion
    monkeypatch.setattr("app.models.llm_client.OpenAI", sdk)
    client = LLMClient(api_key="test-key", base_url="http://localhost:11434/v1", model="test-model")

    with pytest.raises(ModelResponseError, match=message) as error:
        client.complete("Instructions", "Input")

    assert error.value.reason == reason
    assert sdk.call_args.kwargs["max_retries"] == 0
    create.assert_called_once()
    assert client.calls == 1
    assert client.usage == {"prompt_tokens": 11, "completion_tokens": 5, "reasoning_tokens": 3}
    assert client.metadata["finish_reason"] == (finish_reason if has_choices else None)
    assert client.raw_response == content
    create.side_effect = APIConnectionError(request=Request("POST", "http://localhost"))
    with pytest.raises(APIConnectionError):
        client.complete("Instructions", "Input")
    assert client.raw_response is None and client.usage is None and not client.metadata


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504])
def test_retry_transient_http_error(status, api_error, retry_sleep):
    request = Mock(side_effect=[api_error(status), "response"])
    attempts = []
    assert complete_with_retry(request, on_attempt=attempts.append) == "response"
    assert request.call_count == 2
    retry_sleep.assert_called_once_with(1)
    assert attempts == [
        {"status": "error", "reason": "APIStatusError", "retryable": True, "status_code": status,
         "retry_delay_seconds": 1},
        {"status": "success"},
    ]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 501])
def test_permanent_error_stops_retries_immediately(status, api_error, retry_sleep):
    error = api_error(status)
    request = Mock(side_effect=[APIConnectionError(request=error.request), error])
    attempts = []
    with pytest.raises(APIStatusError) as caught:
        complete_with_retry(request, on_attempt=attempts.append)
    assert caught.value is error
    assert request.call_count == 2
    assert retry_sleep.call_args_list == [call(1)]
    assert attempts[-1] == {
        "status": "error", "reason": "APIStatusError", "retryable": False, "status_code": status,
    }


def test_retry_limit_propagates_last_error(api_error, retry_sleep):
    errors = [api_error(status) for status in (503, 429, 500, 504)]
    request = Mock(side_effect=errors)
    attempts = []
    with pytest.raises(APIStatusError) as caught:
        complete_with_retry(request, on_attempt=attempts.append)
    assert caught.value is errors[-1]
    assert [entry["status_code"] for entry in attempts] == [503, 429, 500, 504]
    assert retry_sleep.call_args_list == [call(1), call(2), call(4)]
    assert "retry_delay_seconds" not in attempts[-1]


@pytest.mark.parametrize("error", [
    APIError("Unknown", Request("POST", "http://localhost"), body=None),
    ModelResponseError("empty_response", "Empty"),
    ValueError("Unexpected"),
])
def test_non_transient_error_is_not_retried(error, retry_sleep):
    request = Mock(side_effect=error)
    attempts = []
    with pytest.raises(type(error)) as caught:
        complete_with_retry(request, on_attempt=attempts.append)
    assert caught.value is error
    request.assert_called_once_with()
    retry_sleep.assert_not_called()
    assert attempts[0]["status"] == "error"
    assert "retry_delay_seconds" not in attempts[0]
