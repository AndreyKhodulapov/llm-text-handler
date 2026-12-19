import logging

from pydantic import ValidationError

from llm_client import LLMClient
from prompts import PROMPTS, Prompt
from schemas import StructuredTextResult

logger = logging.getLogger(__name__)

_VALIDATION_MESSAGES = {
    "json_invalid": "Модель вернула невалидный JSON",
    "model_type": "Ожидался JSON-объект",
    "missing": "Отсутствует обязательное поле",
    "string_type": "Ожидалась строка",
    "list_type": "Ожидался массив",
    "string_too_short": "Строка не должна быть пустой",
    "too_short": "Слишком мало элементов",
    "too_long": "Слишком много элементов",
    "literal_error": "Недопустимое значение поля",
    "extra_forbidden": "Неизвестное поле",
}


def _format_validation_error(exc: ValidationError) -> str:
    messages = []
    for error in exc.errors(include_input=False, include_url=False):
        field = ".".join(map(str, error["loc"]))
        message = _VALIDATION_MESSAGES.get(error["type"], error["msg"])
        if field == "key_points" and error["type"] in {"too_short", "too_long"}:
            message = "Ожидалось ровно три элемента"
        messages.append(f"{field}: {message}" if field else message)
    return ". ".join(messages)


def process_text(text: str, client: LLMClient, prompt: Prompt = PROMPTS["v0"]) -> StructuredTextResult:
    text = text.strip()
    if not text:
        raise ValueError("Входной текст пуст.")

    response = client.complete(prompt.system_prompt, prompt.render(text))
    try:
        return StructuredTextResult.model_validate_json(response)
    except ValidationError as exc:
        logger.debug("Ответ LLM: %r", response)
        raise ValueError(_format_validation_error(exc)) from exc
