import asyncio

from fastapi import APIRouter, HTTPException, Request

from app.models.llm_healthcheck import check_llm_models
from app.services.run_service import RunService

router = APIRouter(tags=["Состояние сервиса"])


@router.get("/ping", summary="Проверить доступность HTTP-сервиса")
async def ping() -> dict[str, str]:
    return {"status": "ok"}


@router.get(
    "/healthcheck", summary="Проверить готовность к генерации", responses={503: {"description": "Сервис не готов"}},
)
async def healthcheck(request: Request) -> dict[str, str]:
    """Проверяет обработчики и списки моделей для ролей с включённой проверкой. Генерацию не запускает."""
    service: RunService | None = getattr(request.app.state, "run_service", None)
    if service is None or not service.ready:
        raise HTTPException(status_code=503, detail="Обработчики не готовы")
    try:
        await asyncio.to_thread(check_llm_models, *request.app.state.llm_settings)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Модели LLM недоступны") from exc
    return {"status": "ready"}
