from datetime import datetime
from typing import Literal

from pydantic import BaseModel, UUID4

from app.api.errors import BAD_REQUEST, error_response, server_error_response
from app.core.errors import EmptyInputError
from app.graph.schemas import PipelineResponse


class RunAccepted(BaseModel):
    run_id: UUID4
    created_at: datetime
    status: Literal["queued"]


NOT_FOUND = "Запуск не найден"


SUBMIT_RESPONSES = {
    202: {
        "description": "Документ сохранён и поставлен в очередь",
        "content": {"application/json": {"example": {
            "run_id": "fa456e59-9c62-4a78-98fa-f81f0b249850",
            "created_at": "2026-12-24T08:00:00Z",
            "status": "queued",
        }}},
    },
    400: error_response(BAD_REQUEST),
    422: {
        "model": PipelineResponse,
        "description": "Необходимо указать имя пользователя и текст",
        "content": {"application/json": {"example": {
            "status": "VALIDATION_ERROR", "message_for_user": str(EmptyInputError()), "response": None,
        }}},
    },
    503: server_error_response("Приём документов временно недоступен"),
}

RESULT_RESPONSES = {
    200: {
        "description": "Публичное состояние обработки документа",
        "content": {"application/json": {"examples": {
            "pending": {"value": PipelineResponse.pending().model_dump()},
            "failed": {"value": PipelineResponse.failed().model_dump()},
            "done": {"value": {
                "status": "DONE",
                "message_for_user": "Ваш запрос успешно обработан",
                "response": {
                    "summary": "Команда согласовала выпуск тестовой версии формы.",
                    "category": "meeting",
                    "sentiment": "neutral",
                    "key_points": [
                        "Выпуск запланирован на 18 декабря.",
                        "Ира проверит поля и тексты ошибок к 16 декабря.",
                        "Павел соберёт отзывы пяти коллег после релиза.",
                    ],
                    "final_answer": "Напоминаю, что 18 декабря выпускаем тестовую версию формы заявки.",
                },
            }},
        }}},
    },
    404: error_response(NOT_FOUND),
    503: server_error_response("Чтение результата временно недоступно"),
}
