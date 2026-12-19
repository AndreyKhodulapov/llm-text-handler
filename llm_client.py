from openai import OpenAI


class LLMClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        reasoning_effort: str | None = None,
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
        self._extra_body = {"reasoning_effort": reasoning_effort} if reasoning_effort else None

    def complete(self, system_prompt: str, text: str) -> str:
        self.calls += 1
        self.usage = None
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            response_format={"type": "json_object"},
            extra_body=self._extra_body,
        )

        if completion.usage:
            self.usage = completion.usage.model_dump(include={"prompt_tokens", "completion_tokens"})
        if not completion.choices:
            raise ValueError("Модель не вернула ответ.")

        choice = completion.choices[0]
        if choice.finish_reason == "length":
            raise ValueError("Ответ модели был обрезан по лимиту токенов.")

        content = choice.message.content
        if not content or not content.strip():
            raise ValueError("Модель вернула пустой ответ.")
        return content
