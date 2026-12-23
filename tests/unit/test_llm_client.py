from unittest.mock import Mock

import pytest

from llm_client import LLMClient


@pytest.mark.parametrize(("content", "finish_reason", "has_choices", "message"), [
    (None, "stop", False, "Модель не вернула ответ"),
    (None, "stop", True, "Модель вернула пустой ответ"),
    ("   ", "stop", True, "Модель вернула пустой ответ"),
    ('{"summary":', "length", True, "Ответ модели был обрезан"),
])
def test_client_raises_on_incomplete_response(
    monkeypatch, make_completion, content, finish_reason, has_choices, message,
):
    completion = make_completion(content, finish_reason=finish_reason)
    if not has_choices:
        completion.choices = []
    sdk = Mock()
    create = sdk.return_value.chat.completions.create
    create.return_value = completion
    monkeypatch.setattr("llm_client.OpenAI", sdk)
    client = LLMClient(api_key="test-key", base_url="http://localhost:11434/v1", model="test-model")

    with pytest.raises(ValueError, match=message):
        client.complete("Instructions", "Input")

    assert sdk.call_args.kwargs["max_retries"] == 0
    create.assert_called_once()
    assert client.calls == 1
    assert client.metadata["finish_reason"] == (finish_reason if has_choices else None)
