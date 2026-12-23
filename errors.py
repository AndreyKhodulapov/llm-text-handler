from openai import APIConnectionError, APIError, APIStatusError


class EmptyInputError(ValueError):
    def __init__(self) -> None:
        super().__init__("Входной текст не должен быть пустым")


class ModelResponseError(ValueError):
    """A defect in the model's output, distinct from an API or execution failure."""

    def __init__(self, reason: str, message: str, **details: str | int) -> None:
        super().__init__(message)
        self.reason = reason
        self.details = details


def require_content(content: str | None) -> str:
    if content is None or not content.strip():
        raise ModelResponseError("empty_response", "Модель вернула пустой ответ.")
    return content


def is_retryable_api_error(exc: APIError) -> bool:
    # APITimeoutError is a subclass of APIConnectionError.
    if isinstance(exc, APIConnectionError):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code in {408, 429, 500, 502, 503, 504}
