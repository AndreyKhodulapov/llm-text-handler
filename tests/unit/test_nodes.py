import json
from unittest.mock import Mock

import pytest

import nodes
from extraction import EmptyInputError, validate_input
from schemas import StructuredTextResult
from state import PipelineState


@pytest.mark.parametrize("text", ["", " \n\t ", "\u00a0"])
def test_input_validation_raises_specific_error_for_blank_document(text):
    with pytest.raises(EmptyInputError, match="Входной текст не должен быть пустым"):
        validate_input(text)


def test_extract_preserves_original_text_numbers_and_negation():
    text = "  В отчётах нет 3 задач, а в письме не указаны 12 дат.  "
    state = PipelineState(text)
    nodes.extract(state)
    assert state.extracted.text == text
    assert state.extracted.numbers == {3, 12}
    assert {"отчёт", "задача", "дата", "не", "нет"} <= state.extracted.lemmas
    assert {"в", "а"}.isdisjoint(state.extracted.lemmas)


def test_classify_receives_text_and_records_labels(source_text, labels, make_classifier):
    classifier = make_classifier()
    state = PipelineState(source_text)
    nodes.extract(state)
    nodes.classify(state, classifier=classifier)
    classifier.classify.assert_called_once_with(source_text)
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
):
    state = PipelineState(source_text)
    nodes.extract(state)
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


def test_self_check_records_nli_and_diagnostics(
    graph_threshold, source_text, labels, generator_payload, make_classifier,
):
    state = PipelineState(source_text)
    nodes.extract(state)
    state.result = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
    classifier = make_classifier(scores=[0.8, 0.9, 0.4, 0.7])

    nodes.self_check(state, classifier=classifier, threshold=graph_threshold)

    assert state.needs_judge is True
    assert state.step_result == "min_entailment=0.4, threshold=0.5, needs_judge=True"
    assert state.step_metadata["entailment"] == {
        "summary": 0.8, "key_points[0]": 0.9, "key_points[1]": 0.4, "key_points[2]": 0.7,
    }
    assert state.step_metadata["min_entailment"] == 0.4
    assert state.step_metadata["threshold"] == graph_threshold
    assert state.step_metadata["added_numbers"] == ()
    assert state.step_metadata["missing_numbers"] == ()


@pytest.mark.parametrize(("score", "needs_judge"), [(0.4, True), (0.5, False)])
def test_diagnostic_error_preserves_nli_route(
    score, needs_judge, graph_threshold, source_text, generator_payload, labels, make_classifier, monkeypatch,
):
    state = PipelineState(source_text)
    nodes.extract(state)
    state.result = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
    classifier = make_classifier(scores=[0.9, score, 0.9, 0.9])
    monkeypatch.setattr(nodes, "compare_sets", Mock(side_effect=ValueError("number too long")))

    nodes.self_check(state, classifier=classifier, threshold=graph_threshold)

    assert state.needs_judge is needs_judge
    assert state.step_metadata["min_entailment"] == score
    assert state.step_metadata["diagnostic_error"] == "number too long"


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_judge_sends_source_and_five_fields_and_records_verdict(
    verdict, source_text, generator_payload, labels, make_client,
):
    state = PipelineState(source_text)
    nodes.extract(state)
    state.result = StructuredTextResult.from_response(json.dumps(generator_payload), labels)
    answer = {"verdict": verdict, "issues": ["Исправьте число."] if verdict == "FAIL" else []}
    judge = make_client(json.dumps(answer), model="test-judge")
    factory = Mock(return_value=judge)

    if verdict == "FAIL":
        with pytest.raises(ValueError, match="Judge отклонил ответ"):
            nodes.judge(state, client_factory=factory)
        assert state.step_metadata["error_kind"] == "judge_rejected"
    else:
        nodes.judge(state, client_factory=factory)

    factory.assert_called_once_with()
    judge.complete.assert_called_once()
    system_prompt, user_prompt = judge.complete.call_args.args
    assert '"verdict":"PASS"' in system_prompt
    assert json.loads(user_prompt) == {"source": source_text, "result": state.result.model_dump()}
    assert state.self_check.model_dump() == answer
    assert state.step_metadata["verdict"] == verdict
    assert state.step_metadata["issues"] == answer["issues"]
    assert state.step_metadata["actual_model"] == "test-judge"
    assert state.step_metadata["usage"] == judge.usage
    assert state.generation_calls == 0
    assert state.judge_calls == 1
