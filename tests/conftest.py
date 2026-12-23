from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from classifier import DocumentClassifier
from schemas import ClassificationResult


@pytest.fixture
def source_text():
    return "На встрече обсудили 3 задачи. Отчёты не готовы."


@pytest.fixture
def generator_payload():
    return {
        "summary": "На встрече обсудили задачи.",
        "key_points": ["Задач было 3.", "Обсуждение прошло на встрече.", "Отчёты не готовы."],
        "helpful_response": "Уточните срок подготовки отчётов.",
    }


@pytest.fixture
def labels():
    return ClassificationResult(
        category="meeting",
        sentiment="neutral",
        intent="generate_text",
        category_scores={"meeting": 0.9},
        sentiment_scores={"neutral": 0.8},
        intent_scores={"generate_text": 0.7},
    )


@pytest.fixture
def make_classifier(labels):
    def make(*, scores=None):
        classifier = Mock(spec_set=DocumentClassifier)
        classifier.classify.return_value = labels
        classifier.entailment.return_value = 0.9
        classifier.entailment.side_effect = scores
        return classifier

    return make


@pytest.fixture
def make_client():
    def make(*outcomes, model="test-model"):
        return SimpleNamespace(
            complete=Mock(side_effect=outcomes),
            metadata={"actual_model": model},
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )

    return make


@pytest.fixture
def make_completion():
    def make(content, *, model="test-model", finish_reason="stop"):
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        return SimpleNamespace(id="test-completion", model=model, choices=[choice], usage=None)

    return make


@pytest.fixture
def graph_threshold(monkeypatch):
    threshold = 0.5
    monkeypatch.setenv("SELF_CHECK_THRESHOLD", str(threshold))
    return threshold
