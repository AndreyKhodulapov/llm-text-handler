import json

import pytest
from pydantic import ValidationError

from schemas import JudgeResult, PipelineResponse, StructuredTextResult, TextResult


@pytest.mark.parametrize("field", ["status", "message_for_user", "response"])
def test_public_response_requires_all_fields_even_when_result_is_null(field):
    payload = {"status": "PENDING", "message_for_user": "Ваш запрос в обработке", "response": None}
    del payload[field]
    with pytest.raises(ValidationError) as exc:
        PipelineResponse.model_validate(payload)
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(("status", "with_result"), [
    ("failed", False), ("DONE", False), ("PENDING", True), ("VALIDATION_ERROR", True),
])
def test_public_response_rejects_unknown_or_inconsistent_status(status, with_result, generator_payload, labels):
    result = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
    with pytest.raises(ValidationError):
        PipelineResponse(status=status, message_for_user="Message", response=result if with_result else None)


def test_generation_schema_maps_three_model_fields_to_five_result_fields(generator_payload, labels):
    response = json.dumps(generator_payload)
    assert TextResult.model_validate_json(response).model_dump() == generator_payload
    assert StructuredTextResult.from_response(response, labels).model_dump() == {
        "summary": generator_payload["summary"],
        "key_points": generator_payload["key_points"],
        "final_answer": generator_payload["helpful_response"],
        "category": "meeting",
        "sentiment": "neutral",
    }


@pytest.mark.parametrize(("change", "field", "error_type"), [
    ({}, "summary", "missing"),
    ({"category": "meeting"}, "category", "extra_forbidden"),
    ({"summary": 12}, "summary", "string_type"),
    ({"summary": "  "}, "summary", "string_too_short"),
    ({"key_points": ["one", "two"]}, "key_points", "too_short"),
    ({"key_points": ["one", "two", "three", "four"]}, "key_points", "too_long"),
])
def test_generation_schema_rejects_invalid_fields(generator_payload, change, field, error_type):
    payload = generator_payload | change
    if error_type == "missing":
        del payload[field]
    with pytest.raises(ValidationError) as exc:
        TextResult.model_validate_json(json.dumps(payload))
    (error,) = exc.value.errors()
    assert error["loc"] == (field,)
    assert error["type"] == error_type


@pytest.mark.parametrize(("verdict", "issues", "error_type"), [
    ("PASS", ["Unexpected issue"], "value_error"),
    ("FAIL", [], "value_error"),
    ("FAIL", ["  "], "string_too_short"),
    ("MAYBE", [], "literal_error"),
])
def test_judge_schema_rejects_invalid_verdicts_and_issues(verdict, issues, error_type):
    with pytest.raises(ValidationError) as exc:
        JudgeResult.model_validate_json(json.dumps({"verdict": verdict, "issues": issues}))
    (error,) = exc.value.errors()
    assert error["type"] == error_type
