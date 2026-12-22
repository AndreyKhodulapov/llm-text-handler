import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from llm_client import GenerationSettings, LLMClient


def _graph_generation() -> GenerationSettings:
    try:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
        seed = int(os.getenv("LLM_SEED", "42"))
        max_tokens = int(os.getenv("LLM_MAX_TOKENS", "1024"))
    except ValueError as exc:
        raise ValueError("Проверь LLM_TEMPERATURE, LLM_SEED и LLM_MAX_TOKENS в .env.") from exc
    if not 0 <= temperature <= 2 or max_tokens < 1:
        raise ValueError("Ожидается 0 ≤ LLM_TEMPERATURE ≤ 2 и LLM_MAX_TOKENS ≥ 1.")
    return GenerationSettings(temperature=temperature, seed=seed, max_tokens=max_tokens, stream=False)


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    reasoning_effort: str | None
    generation: GenerationSettings | None

    @classmethod
    def from_env(cls, *, graph: bool, local: bool) -> "LLMSettings":
        base_url = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1").strip()
        if (graph or local) and urlsplit(base_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Для --graph и --record local укажи локальный LLM_BASE_URL в .env.")
        model = os.getenv("LLM_MODEL", "" if graph else "google/gemma-4-31b-it:free").strip()
        if not model:
            raise ValueError("Укажи LLM_MODEL в .env или в переменных окружения.")
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Укажи LLM_API_KEY в .env или в переменных окружения.")
        return cls(
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=os.getenv("LLM_REASONING_EFFORT"),
            generation=_graph_generation() if graph else None,
        )

    def create_client(self) -> LLMClient:
        return LLMClient(
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            generation=self.generation,
        )
