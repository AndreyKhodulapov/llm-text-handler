from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.schemas import (
    NOT_FOUND, READ_UNAVAILABLE, RESULT_RESPONSES, SUBMIT_RESPONSES, SUBMIT_UNAVAILABLE, RunAccepted,
)
from app.core.errors import EmptyInputError, EmptyUserNameError, RunServiceUnavailableError, RunStoreUnavailableError
from app.graph.schemas import PipelineResponse
from app.services.run_service import RunService

router = APIRouter(prefix="/runs", tags=["Обработка документов"])


def _invalid_form(message: str) -> JSONResponse:
    result = PipelineResponse(status="VALIDATION_ERROR", message_for_user=message, response=None)
    return JSONResponse(status_code=422, content=result.model_dump())


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI treats empty form strings as missing before calling submit_run.
    if request.scope.get("endpoint") is submit_run:
        missing = {error["loc"][-1] for error in exc.errors() if error["type"] == "missing"}
        if "text" in missing:
            return _invalid_form(str(EmptyInputError()))
        if "user_name" in missing:
            return _invalid_form(str(EmptyUserNameError()))
        return _invalid_form("Имя пользователя и текст должны быть строками")
    return await request_validation_exception_handler(request, exc)


@router.post(
    "", status_code=202, response_model=RunAccepted, responses=SUBMIT_RESPONSES,
    summary="Отправить документ на обработку",
)
async def submit_run(
    request: Request,
    user_name: Annotated[str, Form(description="Имя владельца запуска")],
    text: Annotated[str, Form(description="Исходный текст документа")],
) -> RunAccepted | JSONResponse:
    """Сохраняет документ и возвращает UUID для опроса статуса без ожидания результата графа."""
    service: RunService = request.app.state.run_service
    try:
        context = await service.submit(user_name, text)
    except (EmptyInputError, EmptyUserNameError) as exc:
        return _invalid_form(str(exc))
    except (RunServiceUnavailableError, RunStoreUnavailableError, OSError) as exc:
        raise HTTPException(status_code=503, detail=SUBMIT_UNAVAILABLE) from exc
    return RunAccepted(run_id=context.run_id, created_at=context.created_at, status="queued")


@router.get("/{user_name}/{run_id}", responses=RESULT_RESPONSES, summary="Получить результат обработки")
async def get_run(request: Request, user_name: str, run_id: UUID) -> PipelineResponse:
    """Только DONE содержит результат. При PIPELINE_DEBUG=true сообщение включает этап и статус запуска.

    PENDING с status=failed означает завершение с ошибкой. Чужой и неизвестный UUID дают одинаковый ответ 404.
    """
    service: RunService = request.app.state.run_service
    try:
        snapshot = service.get(user_name, run_id)
    except RunStoreUnavailableError as exc:
        raise HTTPException(status_code=503, detail=READ_UNAVAILABLE) from exc
    if snapshot is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    return snapshot.to_response(debug=request.app.state.debug)
