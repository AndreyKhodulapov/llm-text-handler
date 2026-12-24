import logging
from uuid import uuid4

from fastapi import Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.v1 import is_v1_request
from app.core.errors import RunServiceUnavailableError, RunStoreUnavailableError
from app.core.pipeline_logging import log_event

BAD_REQUEST = "Не удалось прочитать запрос. Проверьте формат данных."
SERVER_ERROR = "Не удалось выполнить запрос. Попробуйте позже."


class ErrorResponse(BaseModel):
    detail: str


def error_response(message: str) -> dict:
    return {
        "model": ErrorResponse, "description": message,
        "content": {"application/json": {"example": {"detail": message}}},
    }


def server_error_response(description: str) -> dict:
    return {
        **error_response(SERVER_ERROR),
        "description": description,
        "headers": {
            "X-Request-ID": {
                "description": "Идентификатор запроса для поиска ошибки в журнале",
                "schema": {"type": "string", "format": "uuid"},
            },
        },
    }


def _server_error(scope: Scope, exc: Exception, status_code: int) -> JSONResponse:
    request_id = str(uuid4())
    log_event(
        logging.ERROR, event="http_error", request_id=request_id, status_code=status_code,
        route=getattr(scope.get("route"), "path", None), error_type=type(exc).__name__,
        cause_type=type(exc.__cause__).__name__ if exc.__cause__ else None,
    )
    headers = {"X-Request-ID": request_id}
    if isinstance(exc, HTTPException) and exc.headers:
        for name, value in exc.headers.items():
            if name.lower() == "retry-after":
                headers["Retry-After"] = value
    return JSONResponse(status_code=status_code, content={"detail": SERVER_ERROR}, headers=headers)


async def http_error_handler(request: Request, exc: HTTPException) -> Response:
    if not is_v1_request(request.scope):
        return await http_exception_handler(request, exc)
    if exc.status_code >= 500:
        return _server_error(request.scope, exc, exc.status_code)

    if exc.status_code == 400:
        message = BAD_REQUEST
    elif exc.status_code == 404 and "endpoint" not in request.scope:
        message = "Адрес не найден"
    elif exc.status_code == 405:
        message = "Метод не поддерживается для этого адреса"
    else:
        return await http_exception_handler(request, exc)
    return JSONResponse(status_code=exc.status_code, content={"detail": message}, headers=exc.headers)


class SafeHTTPErrorMiddleware:
    """Handle unexpected HTTP errors before Starlette re-raises them to the server's traceback logger."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not is_v1_request(scope):
            await self.app(scope, receive, send)
            return

        started = False

        async def send_message(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, send_message)
        except Exception as exc:
            if started:
                raise
            status_code = 503 if isinstance(exc, (RunServiceUnavailableError, RunStoreUnavailableError)) else 500
            response = _server_error(scope, exc, status_code)
            await response(scope, receive, send)
