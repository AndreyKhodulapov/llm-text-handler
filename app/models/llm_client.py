from collections.abc import Callable
from time import sleep
from typing import Literal, TypedDict
from urllib.parse import urlsplit

from openai import APIError, APIStatusError, OpenAI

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
    ) -> None:
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )
        self.calls = 0
        self.usage = None
        self._model = model
        self._generation = generation
        self.metadata = {}
        self._extra_body = None
        if reasoning_effort:
            if urlsplit(base_url).hostname == "openrouter.ai":
                self._extra_body = {"reasoning": {"effort": reasoning_effort}}
            else:
                self._extra_body = {"reasoning_effort": reasoning_effort}

    def complete(self, system_prompt: str, text: str) -> str:
        self.calls += 1
        self.usage = None
        self.metadata = {}
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            response_format={"type": "json_object"},
            extra_body=self._extra_body,
            **(self._generation or {}),
        )

        self.metadata = {
            "generation_id": completion.id,
            "actual_model": completion.model,
            "provider": getattr(completion, "provider", None),
            "finish_reason": None,
        }
        if completion.usage:
            self.usage = completion.usage.model_dump(include={"prompt_tokens", "completion_tokens"})
            details = completion.usage.completion_tokens_details
            self.usage["reasoning_tokens"] = details.reasoning_tokens if details else None
        if not completion.choices:
            raise ModelResponseError("no_choices", "Модель не вернула ответ.")

        choice = completion.choices[0]
        self.metadata["finish_reason"] = choice.finish_reason
        if choice.finish_reason == "length":
            raise ModelResponseError("truncated_response", "Ответ модели был обрезан по лимиту токенов.")

        return require_content(choice.message.content)
