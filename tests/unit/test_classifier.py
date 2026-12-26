import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.models.classifier import (
    CATEGORY_MODEL, CATEGORY_REVISION, SENTIMENT_MODEL, SENTIMENT_REVISION, DocumentClassifier, NLIPairTooLongError,
)


@pytest.fixture
def models(monkeypatch, tmp_path):
    def cached(name, filename, *, revision):
        return str(tmp_path / name / revision / filename)

    lookup = Mock(side_effect=cached)
    download = Mock(side_effect=cached)
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lookup)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    transformers = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    weights = transformers.AutoModelForSequenceClassification.from_pretrained
    tokenizer = transformers.AutoTokenizer.from_pretrained
    tokenizer.return_value.model_max_length = 512
    weights.return_value.config = SimpleNamespace(
        label2id={"entailment": 0}, id2label={0: "neutral", 1: "positive", 2: "negative"},
        num_labels=3, max_position_embeddings=1024,
    )
    return SimpleNamespace(lookup=lookup, download=download, weights=weights, tokenizer=tokenizer)


def test_pinned_snapshots_are_loaded_locally(models, tmp_path):
    classifier = DocumentClassifier.load()
    assert classifier.category.max_length == classifier.sentiment.max_length == 512
    models.download.assert_not_called()
    for name, revision in [(CATEGORY_MODEL, CATEGORY_REVISION), (SENTIMENT_MODEL, SENTIMENT_REVISION)]:
        directory = tmp_path / name / revision
        models.weights.assert_any_call(directory, use_safetensors=True, local_files_only=True)
        models.tokenizer.assert_any_call(directory, local_files_only=True)
    assert models.weights.return_value.cpu.return_value.eval.call_count == 2


def test_oversized_nli_pair_skips_inference(models):
    classifier = DocumentClassifier.load()
    models.tokenizer.return_value.return_value = {"input_ids": SimpleNamespace(shape=(1, 513))}
    with pytest.raises(NLIPairTooLongError):
        classifier.entailment("source", "claim")
    classifier.category.model.assert_not_called()


def test_only_missing_files_downloaded(models):
    cached = models.lookup.side_effect

    def partial(name, filename, *, revision):
        if (name, filename) in {(CATEGORY_MODEL, "model.safetensors"), (SENTIMENT_MODEL, "tokenizer.json")}:
            return None
        return cached(name, filename, revision=revision)

    models.lookup.side_effect = partial
    DocumentClassifier.load()
    assert models.download.call_count == 2
    models.download.assert_any_call(CATEGORY_MODEL, "model.safetensors", revision=CATEGORY_REVISION)
    models.download.assert_any_call(SENTIMENT_MODEL, "tokenizer.json", revision=SENTIMENT_REVISION)


def test_download_failure(models):
    models.lookup.side_effect = None
    models.lookup.return_value = None
    models.download.side_effect = OSError("private")
    with pytest.raises(RuntimeError, match="скачать") as error:
        DocumentClassifier.load()
    assert "private" not in str(error.value)
    models.weights.assert_not_called()


def test_corrupt_cache_does_not_trigger_download(models):
    models.tokenizer.side_effect = ValueError("private")
    with pytest.raises(RuntimeError, match="из кэша") as error:
        DocumentClassifier.load()
    assert "private" not in str(error.value)
    models.download.assert_not_called()
