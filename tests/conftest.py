from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from httpx import Request, Response
from openai import APIStatusError

from app.graph.schemas import ClassificationResult
from app.models.classifier import (
    CATEGORY_HYPOTHESES, INTENT_HYPOTHESES, DocumentClassifier, LabeledLogits, SemanticProfile,
)


@pytest.fixture(autouse=True)
def retry_sleep(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr("app.models.llm_client.sleep", sleep)
    return sleep


@pytest.fixture
def api_error():
    def make(status):
        response = Response(status, request=Request("POST", "http://localhost:11434/v1"))
        return APIStatusError("Private API error", response=response, body=None)

    return make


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
        classifier.extract_features.side_effect = lambda text: SemanticProfile(
            category=LabeledLogits(tuple(CATEGORY_HYPOTHESES), torch.tensor([2., 0., 0., 0., 0., 0., 0.])),
            intent=LabeledLogits(tuple(INTENT_HYPOTHESES), torch.tensor([0., 0., 0., 0., 2.])),
            sentiment=LabeledLogits(("neutral", "positive", "negative"), torch.tensor([2., 0., 0.])),
        )
        classifier.entailment.return_value = 0.9
        classifier.entailment.side_effect = scores
        return classifier

    return make


@pytest.fixture
def make_client():
    def make(*outcomes, model="test-model", respond=None):
        client = SimpleNamespace(
            model=model, raw_response=None,
            metadata={"actual_model": model},
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )
        request = Mock(side_effect=outcomes) if respond is None else respond

        def complete(system, user):
            client.raw_response = None
            client.raw_response = request(system, user)
            return client.raw_response

        client.complete = Mock(side_effect=complete)
        return client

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
