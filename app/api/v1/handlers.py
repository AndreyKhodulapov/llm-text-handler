from fastapi import Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.v1 import is_v1_request
from app.api.v1.routes import submit_run
from app.core.errors import EmptyInputError, EmptyUserNameError
from app.graph.schemas import PipelineResponse


def _invalid_form(message: str) -> JSONResponse:
    result = PipelineResponse(status="VALIDATION_ERROR", message_for_user=message, response=None)
    return JSONResponse(status_code=422, content=result.model_dump())


async def validation_error_handler(
    request: Request, exc: RequestValidationError | EmptyInputError | EmptyUserNameError,
) -> JSONResponse:
    if isinstance(exc, (EmptyInputError, EmptyUserNameError)):
        return _invalid_form(str(exc))
    if not is_v1_request(request.scope):
        return await request_validation_exception_handler(request, exc)
    errors = exc.errors()
    if request.scope.get("endpoint") is not submit_run:
        # Keep FastAPI's validation shape without echoing input, context or parser messages.
        detail = []
        for error in errors:
            message = "Некорректное значение параметра"
            if tuple(error["loc"]) == ("path", "run_id"):
                message = "Укажите run_id в формате UUID"
            detail.append({"loc": error["loc"], "type": error["type"], "msg": message})
        return JSONResponse(status_code=422, content={"detail": detail})

    # FastAPI treats empty form strings as missing before calling submit_run.
    missing = {error["loc"][-1] for error in errors if error["type"] == "missing"}
    if "text" in missing:
        return _invalid_form(str(EmptyInputError()))
    if "user_name" in missing:
        return _invalid_form(str(EmptyUserNameError()))
    return _invalid_form("Имя пользователя и текст должны быть строками")
