import json
from unittest.mock import Mock, patch

import pytest

from app.core.errors import EmptyInputError, ModelResponseError
from app.graph import nodes
from app.graph.extraction import validate_input
from app.graph.schemas import StructuredTextResult
from app.graph.state import PipelineState


@pytest.mark.parametrize("text", ["", " \n\t ", "\u00a0"])
def test_input_validation_raises_specific_error_for_blank_document(text):
    with pytest.raises(EmptyInputError, match="Входной текст не должен быть пустым"):
        validate_input(text)


def test_extract_preserves_original_text_and_profile(make_classifier):
    text = "  В отчётах нет 3 задач, а в письме не указаны 12 дат.  "
    state = PipelineState(text)
    classifier = make_classifier()
    nodes.extract(state, classifier=classifier)
    classifier.extract_features.assert_called_once_with(text)
    assert state.extracted.text == text
    assert state.step_result == "category=7, intent=5, sentiment=3"


def test_classify_receives_profile_and_records_labels(source_text, labels, make_classifier):
    classifier = make_classifier()
    state = PipelineState(source_text)
    nodes.extract(state, classifier=classifier)
    with patch.object(nodes, "decide", return_value=labels) as decide:
        nodes.classify(state)
    decide.assert_called_once_with(state.extracted.profile)
    classifier.classify.assert_not_called()
    assert state.classification == labels
    assert state.step_metadata == labels.model_dump()


@pytest.mark.parametrize(
    ("category", "sentiment", "language", "example", "example_text", "category_instruction", "tone_instruction"),
    [
        pytest.param("meeting", "neutral", "ru", "meeting", "Лада вышлет",
                     "Сохрани принятые решения", "Пиши спокойно", id="meeting-example-ru"),
        pytest.param("support", "neutral", "en", "support", "Жанна проверила",
                     "Account for what the user already tried", "Use a calm", id="support-example-en"),
        pytest.param("complaint", "negative", "ru", None, None,
                     "Признай проблему", "не преуменьшая его опасений", id="complaint-ru"),
        pytest.param("support", "positive", "en", None, None,
                     "Account for what the user already tried", "Acknowledge what the user appreciated",
                     id="positive-support-has-no-example"),
    ],
)
def test_build_selects_instructions_and_example(
    category, sentiment, language, example, example_text, category_instruction, tone_instruction, source_text, labels,
    make_classifier,
):
    state = PipelineState(source_text)
    nodes.extract(state, classifier=make_classifier())
    state.classification = labels.model_copy(update={"category": category, "sentiment": sentiment})

    nodes.build(state, instruction_language=language)

    system_prompt = state.prepared_prompt.system_prompt
    assert category_instruction in system_prompt
    assert tone_instruction in system_prompt
    assert state.prepared_prompt.classification == state.classification
    assert f"<user_input>\n{source_text}\n</user_input>" in state.prepared_prompt.user_prompt
    assert state.example_key == example
    assert state.step_metadata == {"example_key": example, "instruction_language": language}
    if example_text is not None:
        assert "Пример входа" in system_prompt
        assert example_text in system_prompt
    else:
        assert "Пример входа" not in system_prompt


def test_self_check_records_nli(
    graph_threshold, source_text, labels, generator_payload, make_classifier,
):
    state = PipelineState(source_text)
    classifier = make_classifier(scores=[0.8, 0.9, 0.4, 0.7])
    nodes.extract(state, classifier=classifier)
    state.candidate = StructuredTextResult.from_response(json.dumps(generator_payload), labels)

    nodes.self_check(state, classifier=classifier, threshold=graph_threshold)

    assert state.needs_judge is True
    assert state.step_result == "min_entailment=0.4, threshold=0.5, needs_judge=True"
    assert state.step_metadata["entailment"] == {
        "summary": 0.8, "key_points[0]": 0.9, "key_points[1]": 0.4, "key_points[2]": 0.7,
    }
    assert state.step_metadata["min_entailment"] == 0.4
    assert state.step_metadata["threshold"] == graph_threshold


@pytest.mark.parametrize(("score", "needs_judge"), [(0.4, True), (0.5, False)])
def test_self_check_routes_by_minimum_nli(
    score, needs_judge, graph_threshold, source_text, generator_payload, labels, make_classifier,
):
    state = PipelineState(source_text)
    classifier = make_classifier(scores=[0.9, score, 0.9, 0.9])
    nodes.extract(state, classifier=classifier)
    state.candidate = StructuredTextResult.from_response(json.dumps(generator_payload), labels)

    nodes.self_check(state, classifier=classifier, threshold=graph_threshold)

    assert state.needs_judge is needs_judge
    assert state.step_metadata["route"] == ("low_nli" if needs_judge else "nli_pass")
    assert state.step_metadata["min_entailment"] == score


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_judge_sends_source_and_five_fields_and_records_verdict(
    verdict, source_text, generator_payload, labels, make_classifier, make_client,
):
    state = PipelineState(source_text)
    nodes.extract(state, classifier=make_classifier())
    state.candidate = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
    answer = {"verdict": verdict, "issues": ["Исправьте число."] if verdict == "FAIL" else []}
    judge = make_client(json.dumps(answer), model="test-judge")
    factory = Mock(return_value=judge)

    nodes.judge(state, client_factory=factory)
    if verdict == "FAIL":
        assert state.step_metadata["error_kind"] == "judge_rejected"
        assert state.correction_feedback == state.self_check
        assert state.force_judge
        assert state.result is None
    else:
        assert state.correction_feedback is None
        assert state.result == state.candidate

    factory.assert_called_once_with()
    judge.complete.assert_called_once()
    system_prompt, user_prompt = judge.complete.call_args.args
    assert '"verdict":"PASS"' in system_prompt
    assert json.loads(user_prompt) == {"source": source_text, "result": state.candidate.model_dump()}
    assert state.self_check.model_dump() == answer
    assert state.step_metadata["verdict"] == verdict
    assert state.step_metadata["generation_number"] == 1
    assert state.step_metadata["role"] == "judge"
    assert "raw_response" not in state.step_metadata
    assert state.step_metadata["issues"] == answer["issues"]
    assert state.step_metadata["actual_model"] == "test-judge"
    assert state.step_metadata["usage"] == judge.usage
    assert state.generation_calls == 0
    assert state.judge_calls == 1


@pytest.mark.parametrize(("response", "reason"), [
    (" \n", "empty_response"),
    ("not JSON", "json_invalid"),
    ('{"verdict":"PASS"}', "missing"),
    ('{"verdict":"FAIL","issues":[]}', "value_error"),
    ('{"verdict":"PASS","issues":["unexpected"]}', "value_error"),
    ('{"verdict":"FAIL","issues":["  "]}', "string_too_short"),
    ('{"verdict":"PASS","issues":[],"extra":1}', "extra_forbidden"),
])
def test_invalid_judge_output_has_no_invented_verdict_or_issues(
    response, reason, source_text, generator_payload, labels, make_classifier, make_client,
):
    state = PipelineState(source_text)
    nodes.extract(state, classifier=make_classifier())
    state.candidate = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
    judge = make_client(response)

    nodes.judge(state, client_factory=lambda: judge)

    assert state.correction_feedback is None
    assert not state.force_judge
    assert state.can_retry_judge and state.judge_format_reason == reason
    assert state.step_metadata["judge_attempt"] == 1
    assert state.result is None
    assert state.self_check is None
    assert state.step_metadata["error_kind"] == "judge_format"
    assert state.step_metadata["reason"] == reason
    assert "issues" not in state.step_metadata and "verdict" not in state.step_metadata
    judge.complete.assert_called_once()


@pytest.mark.parametrize(("change", "reason", "field"), [
    ({"key_points": ["a", "b"]}, "too_short", "key_points"),
    ({"key_points": ["a", " ", "c"]}, "string_too_short", "key_points.1"),
    ({"key_points": ["a", "b", 3]}, "string_type", "key_points.2"),
    ({"helpful_response": None}, "string_type", "helpful_response"),
    ({"extra": True}, "extra_forbidden", None),
])
def test_validation_records_schema_defects(
    change, reason, field, source_text, labels, generator_payload, make_classifier,
):
    state = PipelineState(source_text, classification=labels)
    nodes.extract(state, classifier=make_classifier())
    nodes.build(state, instruction_language="ru")
    state.raw_response = json.dumps(generator_payload | change)
    nodes.validate(state)
    assert isinstance(state.correction_feedback, ModelResponseError)
    assert state.correction_feedback.reason == reason
    assert state.candidate is state.result is None
    assert not state.force_judge
    assert state.step_metadata["error_kind"] == "generator_format"
    assert state.step_metadata["reason"] == reason
    assert state.step_metadata.get("field") == field


@pytest.mark.parametrize("too_long", [False, True])
def test_corrective_generation_reuses_labels_and_v2_validation(
    source_text, generator_payload, make_classifier, make_client, too_long,
):
    state = PipelineState(source_text)
    classifier = make_classifier()
    nodes.extract(state, classifier=classifier)
    nodes.classify(state)
    nodes.build(state, instruction_language="ru")
    original = state.prepared_prompt
    bad = json.dumps(generator_payload | {"key_points": ["a", "b"]})
    nodes.generate(state, client_factory=lambda: make_client(bad))
    nodes.validate(state)
    nodes.build_fallback(state)
    assert state.generation_number == 2
    assert state.raw_response is state.candidate is state.result is None
    assert not state.can_correct
    assert not state.force_judge
    with pytest.raises(ValueError, match="Нет доступного исправления"):
        nodes.build_fallback(state)
    if too_long:
        generator_payload["helpful_response"] = "слово " * 61
    generator = make_client(json.dumps(generator_payload))
    nodes.generate(state, client_factory=lambda: generator)

    classifier.extract_features.assert_called_once_with(source_text)
    classifier.classify.assert_not_called()
    generator.complete.assert_called_once()
    system, user = generator.complete.call_args.args
    assert system.startswith(original.system_prompt)
    assert user.startswith(original.user_prompt)
    data = json.loads(user.removeprefix(original.user_prompt))
    assert data["previous_response"] == bad
    assert "key_points" in data["reason"] and "ровно три" in data["reason"]
    assert state.generation_calls == 2
    if too_long:
        with pytest.raises(ModelResponseError) as error:
            nodes.validate(state)
        assert error.value.reason == "word_limit"
        assert state.result is None
    else:
        nodes.validate(state)
        assert state.result is None
        assert state.candidate.model_dump() == {
            "summary": generator_payload["summary"],
            "key_points": generator_payload["key_points"],
            "final_answer": generator_payload["helpful_response"],
            "category": original.classification.category,
            "sentiment": original.classification.sentiment,
        }
