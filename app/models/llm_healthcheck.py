import logging

from openai import APIStatusError, APITimeoutError, OpenAI

from app.core.pipeline_logging import log_event
from app.core.settings import LLMSettings


def _model_ids(settings: LLMSettings, role: str) -> set[str]:
    try:
        with OpenAI(
            base_url=settings.base_url, api_key=settings.api_key,
            timeout=min(5.0, settings.timeout_seconds), max_retries=0,
        ) as client:
            return {model.id for model in client.models.list().data}
    except APITimeoutError:
        reason = "истёк таймаут"
    except APIStatusError as exc:
        reason = f"HTTP {exc.status_code}"
    except Exception as exc:
        reason = type(exc).__name__
    raise RuntimeError(
        f"Не удалось получить список моделей ({reason}). Проверь {role}_BASE_URL и {role}_API_KEY. "
        f"Если API не поддерживает /models, задай {role}_CHECK_MODELS=false."
    )


def check_llm_models(generator: LLMSettings, judge: LLMSettings) -> None:
    """Only share a model list when the endpoint and credentials match."""
    available = {}
    for role, settings in (("LLM", generator), ("JUDGE", judge)):
        if not settings.check_models:
            log_event(logging.INFO, event="llm_check_skipped", role=role)
            continue
        key = (settings.base_url.rstrip("/"), settings.api_key)
        if key not in available:
            available[key] = _model_ids(settings, role)
        if settings.model not in available[key]:
            raise RuntimeError(f"Модель {role}_MODEL={settings.model} отсутствует в списке моделей API.")
        log_event(logging.INFO, event="llm_ready", role=role)
