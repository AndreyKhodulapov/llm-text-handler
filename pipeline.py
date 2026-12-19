import logging

from pydantic import ValidationError

from llm_client import LLMClient
from prompts import PROMPTS, Prompt
from schemas import TextResult

logger = logging.getLogger(__name__)


def process_text(text: str, client: LLMClient, prompt: Prompt = PROMPTS["v0"]) -> TextResult:
    text = text.strip()
    if not text:
        raise ValueError("Входной текст пуст.")

    response = client.complete(prompt.system_prompt, prompt.render(text))
    try:
        return TextResult.model_validate_json(response)
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_url=False):
            field = ".".join(map(str, error["loc"])) or "JSON"
            logger.error("Ошибка валидации ответа LLM в %s: %s", field, error["msg"])
        logger.debug("Ответ LLM: %r", response)
        raise ValueError(
            "Ожидался JSON с резюме, тремя ключевыми мыслями и полезным ответом."
        ) from exc
