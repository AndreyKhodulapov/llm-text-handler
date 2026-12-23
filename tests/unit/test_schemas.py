import json

import pytest
from pydantic import ValidationError

from schemas import JudgeResult, StructuredTextResult, TextResult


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
