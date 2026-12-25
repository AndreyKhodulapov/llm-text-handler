import logging

from pydantic import ValidationError

from app.graph.prompts import Prompt
from app.graph.schemas import format_validation_error
from app.models.llm_client import LLMClient
from experiments.prompts import PROMPTS
from experiments.schemas import LegacyTextResult

logger = logging.getLogger(__name__)


def process_text(text: str, client: LLMClient, prompt: Prompt = PROMPTS["v0"]) -> LegacyTextResult:
    text = text.strip()
    if not text:
        raise ValueError("Входной текст пуст.")

    response = client.complete(prompt.system_prompt, prompt.render(text))
    try:
        return LegacyTextResult.model_validate_json(response)
    except ValidationError as exc:
        logger.debug("Ответ LLM: %r", response)
        raise ValueError(format_validation_error(exc)) from exc
