from unittest.mock import Mock

import pytest

from errors import ModelResponseError
from llm_client import LLMClient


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
    monkeypatch.setattr("llm_client.OpenAI", sdk)
    client = LLMClient(api_key="test-key", base_url="http://localhost:11434/v1", model="test-model")

    with pytest.raises(ModelResponseError, match=message) as error:
        client.complete("Instructions", "Input")

    assert error.value.reason == reason
    assert sdk.call_args.kwargs["max_retries"] == 0
    create.assert_called_once()
    assert client.calls == 1
    assert client.usage == {"prompt_tokens": 11, "completion_tokens": 5, "reasoning_tokens": 3}
    assert client.metadata["finish_reason"] == (finish_reason if has_choices else None)
