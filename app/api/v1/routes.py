from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request

from app.api.v1.schemas import (
    NOT_FOUND, READ_UNAVAILABLE, RESULT_RESPONSES, SUBMIT_RESPONSES, SUBMIT_UNAVAILABLE, RunAccepted,
)
from app.core.errors import RunServiceUnavailableError, RunStoreUnavailableError
from app.graph.schemas import PipelineResponse
from app.services.run_service import RunService

router = APIRouter(tags=["Обработка документов"])

SUBMIT_PATH = "/run"
RESULT_PATH = "/request/{user_name}/{run_id}"


@router.post(
    SUBMIT_PATH, status_code=202, responses=SUBMIT_RESPONSES,
    summary="Отправить документ на обработку",
)
async def submit_run(
    request: Request,
    user_name: Annotated[str, Form(description="Имя владельца запуска")],
    text: Annotated[str, Form(description="Исходный текст документа")],
) -> RunAccepted:
    """Сохраняет документ и возвращает UUID для опроса статуса без ожидания результата графа."""
    service: RunService = request.app.state.run_service
    try:
        context = await service.submit(user_name, text)
    except (RunServiceUnavailableError, RunStoreUnavailableError, OSError) as exc:
        raise HTTPException(status_code=503, detail=SUBMIT_UNAVAILABLE) from exc
    return RunAccepted(run_id=context.run_id, created_at=context.created_at, status="queued")


@router.get(RESULT_PATH, responses=RESULT_RESPONSES, summary="Получить результат обработки")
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
