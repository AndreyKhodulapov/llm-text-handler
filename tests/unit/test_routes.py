from unittest.mock import Mock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from app.api.v1.schemas import RunAccepted
from app.core.errors import EmptyInputError, EmptyUserNameError, RunServiceUnavailableError, RunStoreUnavailableError
from app.graph.schemas import PipelineResponse
from app.graph.state import RunContext, RunSnapshot
from app.main import app
from app.services.run_service import RunService


@pytest.fixture
def service(monkeypatch):
    service = Mock(spec_set=RunService)
    monkeypatch.setattr(app.state, "run_service", service, raising=False)
    return service


@pytest.fixture
async def client(service):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client


@pytest.mark.anyio
async def test_ping_does_not_require_workers_or_models(client, service, monkeypatch):
    service.ready = False
    check = Mock()
    monkeypatch.setattr("app.api.inner.check_llm_models", check)
    response = await client.get("/ping")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert (await client.get("/healthcheck")).status_code == 503
    check.assert_not_called()


@pytest.mark.anyio
async def test_healthcheck_tracks_model_availability_without_submitting(client, service, monkeypatch):
    service.ready = True
    settings = (Mock(), Mock())
    monkeypatch.setattr(app.state, "llm_settings", settings, raising=False)
    check = Mock(side_effect=[RuntimeError("private"), None])
    monkeypatch.setattr("app.api.inner.check_llm_models", check)
    failed = await client.get("/healthcheck")
    assert failed.status_code == 503
    assert "private" not in failed.text
    response = await client.get("/healthcheck")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}
    check.assert_called_with(*settings)
    service.submit.assert_not_called()


@pytest.mark.anyio
async def test_submit_returns_only_receipt(client, service):
    context = RunContext(user_id="Ира")
    service.submit.return_value = context
    text = "  На встрече договорились.\n"
    response = await client.post("/v1/run", data={"user_name": context.user_id, "text": text})

    assert response.status_code == 202
    assert response.json() == {
        "run_id": str(context.run_id),
        "created_at": context.created_at.isoformat().replace("+00:00", "Z"),
        "status": "queued",
    }
    service.submit.assert_awaited_once_with(context.user_id, text)
    service.get.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(("field", "error"), [("text", EmptyInputError()), ("user_name", EmptyUserNameError())])
@pytest.mark.parametrize("value", [None, "", " \t\n"])
async def test_invalid_form(client, service, field, error, value):
    form = {"user_name": "user", "text": "private"}
    if value is None:
        del form[field]
    else:
        form[field] = value
    service.submit.side_effect = error
    response = await client.post("/v1/run", data=form)

    assert response.status_code == 422
    assert response.json() == {"status": "VALIDATION_ERROR", "message_for_user": str(error), "response": None}
    if not value:
        service.submit.assert_not_awaited()
    else:
        service.submit.assert_awaited_once_with(form["user_name"], form["text"])


@pytest.mark.anyio
async def test_file_instead_of_text_is_rejected(client, service):
    response = await client.post("/v1/run", data={"user_name": "user"}, files={"text": ("note", b"private")})
    assert response.status_code == 422
    assert response.json()["status"] == "VALIDATION_ERROR"
    assert "private" not in response.text
    service.submit.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("error", [RunServiceUnavailableError, RunStoreUnavailableError, OSError])
async def test_submit_unavailable(client, service, error):
    service.submit.side_effect = error("private")
    response = await client.post("/v1/run", data={"user_name": "user", "text": "text"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Не удалось выполнить запрос. Попробуйте позже."}


@pytest.mark.anyio
async def test_run_not_visible_to_user_returns_404(client, service):
    service.get.return_value = None
    run_id = uuid4()
    response = await client.get(f"/v1/request/other/{run_id}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Запуск не найден"}
    service.get.assert_called_once_with("other", run_id)


@pytest.mark.anyio
async def test_bad_uuid_uses_standard_path_validation(client, service):
    response = await client.get("/v1/request/user/invalid")
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["path", "run_id"]
    service.get.assert_not_called()


@pytest.mark.anyio
async def test_failed_run_returns_stable_public_error(client, service):
    context = RunContext(user_id="Ира")
    service.get.return_value = RunSnapshot.reading_document(context)
    url = f"/v1/request/Ира/{context.run_id}"
    pending = await client.get(url)
    assert pending.status_code == 200 and pending.json()["status"] == "PENDING"
    service.get.return_value = RunSnapshot.failed_before_graph(context, "read_document", OSError("private"))
    for _ in range(2):
        response = await client.get(url)
        assert response.status_code == 200
        assert response.json() == {
            "status": "FAILED", "message_for_user": "Не удалось обработать документ", "response": None,
        }
    service.get.assert_called_with("Ира", context.run_id)


def test_openapi_documents_required_form_and_public_examples():
    spec = app.openapi()
    assert set(spec["paths"]) == {"/v1/run", "/v1/request/{user_name}/{run_id}", "/ping", "/healthcheck"}
    post = spec["paths"]["/v1/run"]["post"]
    form = post["requestBody"]["content"]["application/x-www-form-urlencoded"]["schema"]
    schema = spec["components"]["schemas"][form["$ref"].split("/")[-1]]
    assert set(schema["required"]) == {"user_name", "text"}
    get = spec["paths"]["/v1/request/{user_name}/{run_id}"]["get"]
    assert set(post["responses"]) == {"202", "400", "422", "500", "503"}
    assert set(get["responses"]) == {"200", "404", "422", "500", "503"}
    RunAccepted.model_validate(post["responses"]["202"]["content"]["application/json"]["example"])
    invalid = post["responses"]["422"]["content"]["application/json"]["example"]
    assert PipelineResponse.model_validate(invalid).status == "VALIDATION_ERROR"
    examples = get["responses"]["200"]["content"]["application/json"]["examples"]
    assert PipelineResponse.model_validate(examples["pending"]["value"]).status == "PENDING"
    assert PipelineResponse.model_validate(examples["failed"]["value"]).status == "FAILED"
    assert PipelineResponse.model_validate(examples["done"]["value"]).status == "DONE"
