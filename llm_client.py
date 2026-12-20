from typing import Literal, TypedDict
from urllib.parse import urlsplit

from openai import OpenAI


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
    ) -> None:
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=60.0,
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
            raise ValueError("Модель не вернула ответ.")

        choice = completion.choices[0]
        self.metadata["finish_reason"] = choice.finish_reason
        if choice.finish_reason == "length":
            raise ValueError("Ответ модели был обрезан по лимиту токенов.")

        content = choice.message.content
        if not content or not content.strip():
            raise ValueError("Модель вернула пустой ответ.")
        return content
