import json

import pytest
from pydantic import ValidationError

from app.core.errors import ModelResponseError
from app.graph.prompts import example_block
from app.graph.schemas import JudgeResult, PipelineResponse, StructuredTextResult, TextResult, parse_model_json
from experiments.schemas import LegacyTextResult


@pytest.mark.parametrize(("schema", "raw"), [
    (TextResult, '{"summary":"same","summary":"same"}'),
    (TextResult, r'{"summary":"first","summ\u0061ry":"second"}'),
    (JudgeResult, '{"verdict":"PASS","verdict":"PASS","issues":[]}'),
    (JudgeResult, r'{"verdict":"PASS","issues":[],"\u0069ssues":[]}'),
    (JudgeResult, '{"verdict":"PASS","issues":["Private"],"issues":[]}'),
    (JudgeResult, '{"verdict":"FAIL","issues":["Private"],"verdict":"PASS","issues":[]}'),
    (TextResult, '{"PrivateKey":"PrivateValue","PrivateKey":null}'),
])
def test_model_json_rejects_repeated_decoded_keys(schema, raw):
    with pytest.raises(ModelResponseError) as error:
        parse_model_json(schema, raw)
    assert error.value.reason == "duplicate_key"
    assert error.value.details == {}
    assert "Private" not in str(error.value)


def test_model_json_preserves_pydantic_rejection_of_unpaired_surrogate():
    with pytest.raises(ModelResponseError) as error:
        parse_model_json(JudgeResult, r'{"verdict":"FAIL","issues":["\ud800"]}')
    assert error.value.reason == "json_invalid"


@pytest.mark.parametrize("field", ["status", "message_for_user", "response"])
def test_public_response_requires_all_fields_even_when_result_is_null(field):
    payload = {"status": "PENDING", "message_for_user": "Ваш запрос в обработке", "response": None}
    del payload[field]
    with pytest.raises(ValidationError) as exc:
        PipelineResponse.model_validate(payload)
    assert exc.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(("status", "with_result"), [
    ("failed", False), ("DONE", False), ("PENDING", True), ("FAILED", True), ("VALIDATION_ERROR", True),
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


@pytest.mark.parametrize(("field", "limit"), [
    ("summary", 40), ("key_points.0", 20), ("key_points.1", 20), ("key_points.2", 20), ("helpful_response", 60),
])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_v2_word_limits_apply_to_new_answers_and_examples(field, limit, offset, generator_payload, labels):
    count = limit + offset
    value = "  \n\t\u00a0".join(["слово"] * count)
    if field.startswith("key_points."):
        generator_payload["key_points"][int(field[-1])] = value
    else:
        generator_payload[field] = value
    response = json.dumps(generator_payload)
    example = {"input": "Source", "output": generator_payload}
    if count <= limit:
        assert StructuredTextResult.from_response(response, labels)
        assert example_block(example)
    else:
        with pytest.raises(ModelResponseError) as error:
            StructuredTextResult.from_response(response, labels)
        assert error.value.reason == "word_limit"
        assert error.value.details == {"field": field, "limit": limit, "actual": count}
        assert str(error.value) == f"{field}: допустимо не более {limit} слов, получено {count}."
        with pytest.raises(ModelResponseError):
            example_block(example)


def test_old_reports_and_legacy_cli_accept_long_answers(generator_payload, labels):
    old_result = StructuredTextResult.from_response(json.dumps(generator_payload), labels).model_dump()
    summary = " ".join(["слово"] * 41)
    old_result["summary"] = generator_payload["summary"] = summary
    assert StructuredTextResult.model_validate(old_result).model_dump() == old_result
    assert TextResult.model_validate(generator_payload).summary == summary
    assert LegacyTextResult.model_validate_json(json.dumps(generator_payload)).summary == summary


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
