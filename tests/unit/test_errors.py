import pytest
from httpx import Request, Response
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from app.core.errors import is_retryable_api_error


@pytest.mark.parametrize(("status", "retryable"), [
    (408, True), (429, True), (500, True), (502, True), (503, True), (504, True),
    (400, False), (401, False), (403, False), (404, False), (501, False),
])
def test_api_status_classification(status, retryable):
    response = Response(status, request=Request("POST", "http://localhost"))
    exc = APIStatusError("test", response=response, body=None)
    assert is_retryable_api_error(exc) is retryable


def test_only_known_transport_errors_are_retryable_without_status():
    request = Request("POST", "http://localhost")
    assert is_retryable_api_error(APIConnectionError(request=request))
    assert is_retryable_api_error(APITimeoutError(request=request))
    assert not is_retryable_api_error(APIError("test", request, body=None))
