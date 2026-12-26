import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel

from app.graph.schemas import JudgeResult, TextResult
from app.models.llm_client import DEFAULT_TIMEOUT_SECONDS, GenerationSettings, LLMClient


def documents_dir() -> Path:
    value = os.getenv("DOCUMENTS_DIR", "documents").strip()
    if not value:
        raise ValueError("DOCUMENTS_DIR не должен быть пустым.")
    return Path(value).expanduser()


@dataclass(frozen=True)
class QueueSettings:
    workers: int = 2
    queue_size: int = 100

    def __post_init__(self) -> None:
        if self.workers < 1 or self.queue_size < 1:
            raise ValueError("RUN_WORKERS и RUN_QUEUE_SIZE должны быть положительными целыми числами.")

    @classmethod
    def from_env(cls) -> "QueueSettings":
        try:
            workers = int(os.getenv("RUN_WORKERS", str(cls.workers)))
            queue_size = int(os.getenv("RUN_QUEUE_SIZE", str(cls.queue_size)))
        except ValueError as exc:
            raise ValueError("RUN_WORKERS и RUN_QUEUE_SIZE должны быть целыми числами.") from exc
        return cls(workers=workers, queue_size=queue_size)


def pipeline_log_file() -> Path | None:
    value = os.getenv("PIPELINE_LOG_FILE", "").strip()
    return Path(value) if value else None


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"{name} должен быть true или false.")
    return value == "true"


def pipeline_debug() -> bool:
    return _env_bool("PIPELINE_DEBUG", False)


def self_check_threshold() -> float:
    """Default to the minimum field entailment threshold from experiment 5.5.2."""
    try:
        threshold = float(os.getenv("SELF_CHECK_THRESHOLD", "0.9696914553642273"))
    except ValueError as exc:
        raise ValueError("SELF_CHECK_THRESHOLD должен быть числом от 0 до 1.") from exc
    if not 0 <= threshold <= 1:
        raise ValueError("Ожидается 0 ≤ SELF_CHECK_THRESHOLD ≤ 1.")
    return threshold


def _graph_timeout(prefix: str, default: float) -> float:
    name = f"{prefix}_TIMEOUT_SECONDS"
    message = f"{name} должен быть положительным конечным числом секунд."
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(message) from exc
    if not isfinite(value) or value <= 0:
        raise ValueError(message)
    return value


def _graph_generation(prefix: str, defaults: GenerationSettings | None = None) -> GenerationSettings:
    if defaults is None:
        defaults = GenerationSettings(temperature=0, seed=42, max_tokens=1024, stream=False)
    try:
        temperature = float(os.getenv(f"{prefix}_TEMPERATURE", str(defaults["temperature"])))
        seed = int(os.getenv(f"{prefix}_SEED", str(defaults["seed"])))
        max_tokens = int(os.getenv(f"{prefix}_MAX_TOKENS", str(defaults["max_tokens"])))
    except ValueError as exc:
        raise ValueError(f"Проверь {prefix}_TEMPERATURE, {prefix}_SEED и {prefix}_MAX_TOKENS в .env.") from exc
    if not 0 <= temperature <= 2 or max_tokens < 1:
        raise ValueError(f"Ожидается 0 ≤ {prefix}_TEMPERATURE ≤ 2 и {prefix}_MAX_TOKENS ≥ 1.")
    return GenerationSettings(temperature=temperature, seed=seed, max_tokens=max_tokens, stream=False)


def _validate_base_url(base_url: str, variable: str, *, local: bool) -> None:
    message = f"Укажи корректный HTTP(S) адрес в {variable}."
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError:
        raise ValueError(message) from None
    if (
        url.scheme not in {"http", "https"} or port == 0 or url.username is not None
        or not url.hostname or url.query or url.fragment or any(c.isspace() for c in base_url)
    ):
        raise ValueError(message)
    if local and url.hostname not in {"localhost", "127.0.0.1", "::1", "host.docker.internal"}:
        raise ValueError(f"Для локального запуска укажи локальный адрес в {variable}.")


@dataclass(frozen=True)
class LLMSettings:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    reasoning_effort: str | None
    generation: GenerationSettings | None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    check_models: bool = True
    response_schema: type[BaseModel] | None = None

    @classmethod
    def from_env(cls, *, graph: bool, local: bool) -> "LLMSettings":
        base_url = os.getenv("LLM_BASE_URL", "" if graph else "https://openrouter.ai/api/v1").strip()
        if graph or local:
            _validate_base_url(base_url, "LLM_BASE_URL", local=local)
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
            generation=_graph_generation("LLM") if graph else None,
            timeout_seconds=_graph_timeout("LLM", 120.0) if graph else DEFAULT_TIMEOUT_SECONDS,
            check_models=_env_bool("LLM_CHECK_MODELS", True) if graph and not local else True,
            response_schema=TextResult if graph else None,
        )

    def judge_from_env(self, *, local: bool = True) -> "LLMSettings":
        """Inherit unset generator options without forwarding its key to another URL."""
        base_url = os.getenv("JUDGE_BASE_URL", self.base_url).strip()
        _validate_base_url(base_url, "JUDGE_BASE_URL", local=local)
        model = os.getenv("JUDGE_MODEL", self.model).strip()
        if not model:
            raise ValueError("Укажи JUDGE_MODEL в .env или в переменных окружения.")
        default_key = self.api_key if base_url.rstrip("/") == self.base_url.rstrip("/") else "unused"
        api_key = os.getenv("JUDGE_API_KEY", default_key).strip()
        if not api_key:
            raise ValueError("Укажи JUDGE_API_KEY в .env или в переменных окружения.")
        return LLMSettings(
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=os.getenv("JUDGE_REASONING_EFFORT", self.reasoning_effort),
            generation=_graph_generation("JUDGE", self.generation),
            timeout_seconds=_graph_timeout("JUDGE", self.timeout_seconds),
            check_models=_env_bool("JUDGE_CHECK_MODELS", self.check_models) if not local else True,
            response_schema=JudgeResult,
        )

    def create_client(self) -> LLMClient:
        return LLMClient(
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            generation=self.generation,
            timeout_seconds=self.timeout_seconds,
            response_schema=self.response_schema,
        )
