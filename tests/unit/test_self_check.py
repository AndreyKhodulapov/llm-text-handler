import json
from unittest.mock import Mock, call

import pytest

from app.graph.schemas import StructuredTextResult
from app.graph.self_check import evaluate_nli


@pytest.fixture
def result(generator_payload, labels):
    return StructuredTextResult.from_response(json.dumps(generator_payload), labels)


@pytest.mark.parametrize(("field_score", "needs_judge"), [(0.49, True), (0.5, False), (0.51, False)])
def test_nli_scores_all_four_fields_and_routes_by_minimum(field_score, needs_judge, source_text, result):
    entailment = Mock(side_effect=[0.8, 0.9, field_score, 0.7])

    nli = evaluate_nli(source_text, result, entailment=entailment, threshold=0.5)

    assert entailment.call_args_list == [call(source_text, field) for field in (result.summary, *result.key_points)]
    assert nli.scores == {
        "summary": 0.8, "key_points[0]": 0.9, "key_points[1]": field_score, "key_points[2]": 0.7,
    }
    assert nli.min_entailment == field_score
    assert nli.threshold == 0.5
    assert nli.needs_judge is needs_judge


def test_nli_accepts_probability_endpoints(source_text, result):
    entailment = Mock(side_effect=[0.0, 1.0, 1.0, 1.0])
    nli = evaluate_nli(source_text, result, entailment=entailment, threshold=0.0)
    assert nli.min_entailment == 0.0
    assert not nli.needs_judge


@pytest.mark.parametrize("invalid_score", [-0.01, 1.01, float("nan")])
def test_nli_rejects_scores_outside_probability_range(invalid_score, source_text, result):
    entailment = Mock(side_effect=[0.9, invalid_score, 0.9, 0.9])
    with pytest.raises(ValueError, match="Некорректная оценка entailment"):
        evaluate_nli(source_text, result, entailment=entailment, threshold=0.5)


def test_nli_propagates_model_error(source_text, result):
    entailment = Mock(side_effect=[0.8, ValueError("Пара NLI превышает лимит")])
    with pytest.raises(ValueError, match="Пара NLI превышает лимит"):
        evaluate_nli(source_text, result, entailment=entailment, threshold=0.5)
