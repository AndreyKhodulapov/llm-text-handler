import json
from typing import Annotated, Literal, Self

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from errors import ModelResponseError, require_content

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
KeyPoints = Annotated[list[NonEmptyText], Field(min_length=3, max_length=3)]

Category = Literal[
    "meeting",
    "support",
    "feedback",
    "complaint",
    "sales",
    "general_question",
    "other",
]
Sentiment = Literal["positive", "neutral", "negative"]
Intent = Literal["search_info", "check_status", "diagnose_issue", "perform_action", "generate_text"]


class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClassificationResult(BaseSchema):
    category: Category
    sentiment: Sentiment
    intent: Intent | None
    category_scores: dict[Category, float]
    sentiment_scores: dict[Sentiment, float]
    intent_scores: dict[Intent, float]


class PreparedPrompt(BaseSchema):
    classification: ClassificationResult
    system_prompt: NonEmptyText
    user_prompt: NonEmptyText


class TextResult(BaseSchema):
    summary: NonEmptyText
    key_points: KeyPoints
    helpful_response: NonEmptyText

    def check_v2_limits(self) -> None:
        """Validate new V2 generations and examples without rejecting historical reports."""
        def check(field: str, text: str, limit: int) -> None:
            actual = len(text.split())
            if actual > limit:
                raise ModelResponseError(
                    "word_limit", f"{field}: допустимо не более {limit} слов, получено {actual}.",
                    field=field, limit=limit, actual=actual,
                )

        check("summary", self.summary, 40)
        for index, point in enumerate(self.key_points):
            check(f"key_points.{index}", point, 20)
        check("helpful_response", self.helpful_response, 60)


class LegacyTextResult(BaseSchema):
    summary: NonEmptyText
    category: Category | None = None
    sentiment: Sentiment | None = None
    key_points: KeyPoints
    final_answer: NonEmptyText = Field(validation_alias=AliasChoices("final_answer", "helpful_response"))


class StructuredTextResult(BaseSchema):
    summary: NonEmptyText
    category: Category
    sentiment: Sentiment
    key_points: KeyPoints
    final_answer: NonEmptyText

    @classmethod
    def from_response(cls, response: str, labels: ClassificationResult) -> "StructuredTextResult":
        text = parse_model_json(TextResult, response)
        text.check_v2_limits()
        return cls(
            summary=text.summary,
            category=labels.category,
            sentiment=labels.sentiment,
            key_points=text.key_points,
            final_answer=text.helpful_response,
        )


class PipelineResponse(BaseSchema):
    status: Literal["PENDING", "DONE", "VALIDATION_ERROR"]
    message_for_user: NonEmptyText
    response: StructuredTextResult | None

    @model_validator(mode="after")
    def validate_response(self) -> Self:
        if (self.status == "DONE") != (self.response is not None):
            raise ValueError("Для DONE нужен результат, для остальных статусов — null.")
        return self

    @classmethod
    def pending(cls, *, stage: str, status: Literal["queued", "running", "failed"], debug: bool) -> Self:
        suffix = f" [stage={stage}, status={status}]" if debug else ""
        return cls(status="PENDING", message_for_user=f"Ваш запрос в обработке{suffix}", response=None)


class JudgeResult(BaseSchema):
    verdict: Literal["PASS", "FAIL"]
    issues: list[NonEmptyText]

    @model_validator(mode="after")
    def validate_issues(self) -> Self:
        if (self.verdict == "FAIL") != bool(self.issues):
            raise ValueError("Для FAIL нужны замечания, для PASS список должен быть пустым.")
        return self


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


def format_validation_error(exc: ValidationError) -> str:
    messages = []
    for error in exc.errors(include_input=False, include_url=False):
        field = ".".join(map(str, error["loc"]))
        message = _VALIDATION_MESSAGES.get(error["type"], error["msg"])
        if field == "key_points" and error["type"] in {"too_short", "too_long"}:
            message = "Ожидалось ровно три элемента"
        messages.append(f"{field}: {message}" if field else message)
    return ". ".join(messages)


def _check_unique_keys(pairs: list[tuple[str, object]]) -> None:
    if len({key for key, _ in pairs}) != len(pairs):
        raise ModelResponseError("duplicate_key", "В JSON повторяется имя поля.")


def parse_model_json[T: BaseSchema](schema: type[T], response: str) -> T:
    """Only validation of model-supplied JSON counts as a response defect."""
    response = require_content(response)
    # Inspect decoded names before mapping. Leave value parsing and JSON validation to Pydantic.
    try:
        json.loads(response, object_pairs_hook=_check_unique_keys, parse_int=str)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ModelResponseError("json_invalid", _VALIDATION_MESSAGES["json_invalid"]) from exc
    try:
        return schema.model_validate_json(response)
    except ValidationError as exc:
        first = exc.errors(include_input=False, include_url=False)[0]
        # An unknown key may itself contain arbitrary text from the response.
        details = {}
        if first["loc"] and first["type"] != "extra_forbidden":
            details["field"] = ".".join(map(str, first["loc"]))
        raise ModelResponseError(first["type"], format_validation_error(exc), **details) from exc
