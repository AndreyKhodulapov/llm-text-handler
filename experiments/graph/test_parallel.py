"""Offline test with cached tokenizers: python -m unittest experiments.graph.test_parallel"""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from app.graph.pipeline import build_pipeline
from app.graph.state import PipelineState
from app.models.classifier import (
    CATEGORY_MODEL, CATEGORY_REVISION, SENTIMENT_MODEL, SENTIMENT_REVISION, DocumentClassifier, _Model,
)
from experiments.utils import read_document


def cached_model(name, revision, classes):
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    except OSError as exc:
        raise unittest.SkipTest(f"Missing cached tokenizer for {name}") from exc

    max_length = 512

    def predict(input_ids, **kwargs):
        if input_ids.shape[1] > max_length:
            raise AssertionError("Overlong input reached the model")
        logits = torch.zeros(len(input_ids), classes)
        logits[:, 0] = input_ids.sum(dim=1) % 6
        return SimpleNamespace(logits=logits)

    return _Model(predict, tokenizer, max_length)


class Generator:
    model = "offline"
    raw_response = None
    metadata = {}
    usage = None

    def complete(self, system, prompt):
        text = prompt.partition("\n<user_input>\n")[2].removesuffix("\n</user_input>")
        words = text.split()
        self.raw_response = json.dumps(dict(
            summary=text[:60], key_points=words[:3], helpful_response=" ".join(words[:60]),
        ))
        return self.raw_response


class Judge(Generator):
    def complete(self, system, prompt):
        self.raw_response = '{"verdict":"PASS","issues":[]}'
        return self.raw_response


class ParallelGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = DocumentClassifier(
            cached_model(CATEGORY_MODEL, CATEGORY_REVISION, 2),
            cached_model(SENTIMENT_MODEL, SENTIMENT_REVISION, 3),
            entailment_id=0, sentiment_labels=("neutral", "positive", "negative"),
        )

    def test_shared_graph(self):
        paths = sorted((Path(__file__).resolve().parents[2] / "sample_inputs").glob("*.txt"))
        docs = [text for path in paths if (text := read_document(path)).strip()][:10]
        self.assertEqual(len(docs), 10)
        graph = build_pipeline(self.classifier, Generator, judge_client_factory=Judge)

        def run(text):
            state = graph.run(PipelineState(text))
            self.assertEqual(state.stop_reason, "completed", state.history[-1].error)
            self.assertEqual(state.history[-1].next_node, "END")
            self.assertEqual(state.history[-1].node, "self_check")
            self.assertEqual(state.self_check.verdict, "PASS")
            self.assertEqual(state.judge_calls, 1)
            self.assertEqual(state.result.final_answer, " ".join(text.split()[:60]))
            return state.result, [replace(step, duration_ms=0) for step in state.history]

        expected = [run(doc) for doc in docs]
        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertEqual(list(pool.map(run, docs * 3)), expected * 3)

    def test_only_classification_truncates(self):
        text = "слово " * 700
        graph = build_pipeline(self.classifier, Generator, judge_client_factory=Judge)
        state = graph.run(PipelineState(text))
        self.assertEqual(state.stop_reason, "completed", state.history[-1].error)
        self.assertEqual(state.extracted.text, text)
        self.assertEqual(state.self_check.verdict, "PASS")
