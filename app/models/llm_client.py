from collections.abc import Callable
from time import sleep
from typing import Literal, TypedDict
from urllib.parse import urlsplit

from openai import APIError, APIStatusError, OpenAI
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel

from app.core.errors import ModelResponseError, is_retryable_api_error, require_content

RETRY_DELAYS = (1, 2, 4)
DEFAULT_TIMEOUT_SECONDS = 60.0


def complete_with_retry(
    request: Callable[[], str], *, on_attempt: Callable[[dict[str, object]], None],
) -> str:
    """Repeat one graph request and report each outcome before waiting or returning."""
    delays = iter(RETRY_DELAYS)
    while True:
        attempt: dict[str, object] = {}
        try:
            response = request()
        except APIError as exc:
            retryable = is_retryable_api_error(exc)
            attempt.update(status="error", reason=type(exc).__name__, retryable=retryable)
            if isinstance(exc, APIStatusError):
                attempt["status_code"] = exc.status_code
            delay = next(delays, None)
            if not retryable or delay is None:
                raise
            attempt["retry_delay_seconds"] = delay
        except Exception as exc:
            reason = exc.reason if isinstance(exc, ModelResponseError) else type(exc).__name__
            attempt.update(status="error", reason=reason)
            raise
        else:
            attempt["status"] = "success"
            return response
        finally:
            # An interrupted request has no outcome. Never mask the interrupt in a callback.
            if attempt:
                on_attempt(attempt)
        sleep(delay)


class GenerationSettings(TypedDict):
    temperature: float
    seed: int
    max_tokens: int
    stream: Literal[False]


def _response_format(schema: type[BaseModel] | None) -> ResponseFormat:
    if schema is None:
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()},
    }


class LLMClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        reasoning_effort: str | None = None,
        generation: GenerationSettings | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        response_schema: type[BaseModel] | None = None,
    ) -> None:
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )
        self.calls = 0
        self.usage = None
        self.model = model
        self.raw_response: str | None = None
        self._generation = generation
        self._response_schema = response_schema
        self.metadata = {}
        self._extra_body = None
        if reasoning_effort:
            if urlsplit(base_url).hostname == "openrouter.ai":
                self._extra_body = {"reasoning": {"effort": reasoning_effort}}
            else:
                self._extra_body = {"reasoning_effort": reasoning_effort}

    def complete(self, system_prompt: str, text: str, *, response_schema: type[BaseModel] | None = None) -> str:
        self.calls += 1
        self.raw_response = None
        self.usage = None
        self.metadata = {}
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            response_format=_response_format(response_schema or self._response_schema),
            extra_body=self._extra_body,
            **(self._generation or {}),
        )

        self.metadata = {
            "generation_id": getattr(completion, "id", None),
            "actual_model": getattr(completion, "model", None),
            "provider": getattr(completion, "provider", None),
            "finish_reason": None,
        }
        usage = getattr(completion, "usage", None)
        if callable(getattr(usage, "model_dump", None)):
            self.usage = usage.model_dump(include={"prompt_tokens", "completion_tokens"})
            details = getattr(usage, "completion_tokens_details", None)
            self.usage["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)

        choices = getattr(completion, "choices", None)
        if choices is not None and not isinstance(choices, list):
            raise ModelResponseError("malformed_response", "Некорректный список вариантов ответа.")
        if not choices:
            raise ModelResponseError("no_choices", "Модель не вернула ответ.")

        choice = choices[0]
        self.metadata["finish_reason"] = getattr(choice, "finish_reason", None)
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            self.raw_response = content
        if self.metadata["finish_reason"] == "length":
            raise ModelResponseError("truncated_response", "Ответ модели был обрезан по лимиту токенов.")

        if not hasattr(message, "content"):
            raise ModelResponseError("malformed_response", "В ответе модели отсутствует сообщение или его содержимое.")
        return require_content(content)
