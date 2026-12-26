from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar

from app.graph.schemas import Category, ClassificationResult, Intent, Sentiment

if TYPE_CHECKING:
    from _thread import LockType

    from torch import Tensor
    from transformers import BatchEncoding, PreTrainedModel, PreTrainedTokenizerBase

Label = TypeVar("Label", bound=str)

CATEGORY_MODEL = "MoritzLaurer/bge-m3-zeroshot-v2.0"
CATEGORY_REVISION = "9abf1c8aaeb82a2447809c20753ed0b106b76652"
SENTIMENT_MODEL = "seara/rubert-base-cased-russian-sentiment"
SENTIMENT_REVISION = "d09619927897994a405b7a087b2bb04c5921e3f7"

# Both pinned revisions use a single safetensors file and a fast tokenizer.
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json")


def _cached_file(name: str, revision: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(name, filename, revision=revision)
    if isinstance(cached, str):
        return Path(cached)
    try:
        return Path(hf_hub_download(name, filename, revision=revision))
    except Exception as exc:
        raise RuntimeError(
            f"Не удалось скачать {name}/{filename} ({type(exc).__name__}). "
            "Проверь доступ к Hugging Face и права на запись в кэш."
        ) from None


# E7 used the same hypotheses and candidate order as E2.
CATEGORY_HYPOTHESES: dict[Category, str] = {
    "meeting": "This document describes a meeting, the decisions made or the action items agreed upon by the participants.",
    "support": "The author reports a technical problem or needs help with access or the status of a request.",
    "feedback": "The author shares their experience with a product or service and evaluates it or suggests an improvement.",
    "complaint": "The author complains about poor service, a broken promise or a failure to deliver what they paid for.",
    "sales": "The author is considering a purchase and asks about products, pricing plans or terms of sale.",
    "general_question": "The author asks for an explanation of a general topic or advice on a personal matter.",
    "other": "This is an announcement or a writing task unrelated to the other topics.",
}

# Selected on the 20 I1 examples. Only valid for this set of five hypotheses.
INTENT_THRESHOLD = 0.35
INTENT_HYPOTHESES: dict[Intent, str] = {
    "search_info": "The author wants information, an explanation, advice or a recommendation.",
    "check_status": "The author wants to check the current status of a specific request, transaction or event.",
    "diagnose_issue": "The author needs help identifying the cause of a malfunction or resolving a technical issue.",
    "perform_action": "The author asks someone to carry out an operation or change the state of a service or account.",
    "generate_text": "The author asks for a written message, draft, report or another piece of text.",
}


@dataclass(frozen=True)
class LabeledLogits(Generic[Label]):
    labels: tuple[Label, ...]
    logits: Tensor

    def probabilities(self) -> dict[Label, float]:
        return dict(zip(self.labels, self.logits.softmax(dim=0).tolist(), strict=True))


@dataclass(frozen=True)
class SemanticProfile:
    category: LabeledLogits[Category]
    intent: LabeledLogits[Intent]
    sentiment: LabeledLogits[Sentiment]


def decide(profile: SemanticProfile) -> ClassificationResult:
    """Normalize each group independently, preserving candidate order for ties."""
    category_scores = profile.category.probabilities()
    intent_scores = profile.intent.probabilities()
    sentiment_scores = profile.sentiment.probabilities()
    intent = max(intent_scores, key=intent_scores.__getitem__)
    return ClassificationResult(
        category=max(category_scores, key=category_scores.__getitem__),
        sentiment=max(sentiment_scores, key=sentiment_scores.__getitem__),
        intent=intent if intent_scores[intent] >= INTENT_THRESHOLD else None,
        category_scores=category_scores,
        sentiment_scores=sentiment_scores,
        intent_scores=intent_scores,
    )


@dataclass
class _Model:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    max_length: int
    _tokenizer_lock: LockType = field(default_factory=Lock, init=False, repr=False, compare=False)

    def tokenize(self, text: str | list[str], **options: Any) -> BatchEncoding:
        # Fast tokenizers change shared padding and truncation settings on each call.
        with self._tokenizer_lock:
            return self.tokenizer(text, return_tensors="pt", **options)

    @classmethod
    def load(cls, name: str, revision: str, vocabulary: str) -> Self:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        # With a repo ID Transformers 4.57.6 may query tokenizer metadata even in local-only mode.
        for filename in MODEL_FILES:
            _cached_file(name, revision, filename)
        snapshot = _cached_file(name, revision, vocabulary).parent
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                snapshot, use_safetensors=True, local_files_only=True,
            )
            model.cpu().eval()
            tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
            max_length = min(tokenizer.model_max_length, model.config.max_position_embeddings)
        except Exception as exc:
            raise RuntimeError(
                f"Не удалось загрузить {name} из кэша ({type(exc).__name__}). Проверь файлы ревизии {revision}."
            ) from None
        return cls(model=model, tokenizer=tokenizer, max_length=max_length)


class NLIPairTooLongError(ValueError):
    """The full source and hypothesis do not fit in the NLI model's context."""


@dataclass
class DocumentClassifier:
    category: _Model
    sentiment: _Model
    entailment_id: int
    sentiment_labels: tuple[Sentiment, ...]

    @classmethod
    def load(cls) -> Self:
        """Load both models once at startup and reuse them for all documents."""
        category = _Model.load(CATEGORY_MODEL, CATEGORY_REVISION, "sentencepiece.bpe.model")
        entailment_id = category.model.config.label2id.get("entailment")
        if entailment_id is None:
            raise ValueError("В конфигурации модели категории отсутствует метка entailment.")

        sentiment = _Model.load(SENTIMENT_MODEL, SENTIMENT_REVISION, "vocab.txt")
        config = sentiment.model.config
        labels = tuple(config.id2label[i] for i in range(config.num_labels))
        if labels != ("neutral", "positive", "negative"):
            raise ValueError(f"Неожиданные метки RuBERT: {labels}")

        return cls(category=category, sentiment=sentiment, entailment_id=entailment_id, sentiment_labels=labels)

    def extract_features(self, text: str) -> SemanticProfile:
        """Run the models once per group and keep their raw logits."""
        if not text.strip():
            raise ValueError("Входной текст пуст.")

        import torch

        with torch.inference_mode():
            return SemanticProfile(
                category=self._zero_shot_logits(text, CATEGORY_HYPOTHESES),
                intent=self._zero_shot_logits(text, INTENT_HYPOTHESES),
                sentiment=self._sentiment_logits(text),
            )

    def classify(self, text: str) -> ClassificationResult:
        return decide(self.extract_features(text))

    def entailment(self, source: str, hypothesis: str) -> float:
        """Score one NLI pair independently, using both BGE-M3 classes."""
        import torch

        inputs = self.category.tokenize(source, text_pair=hypothesis, truncation=False)
        if inputs["input_ids"].shape[1] > self.category.max_length:
            raise NLIPairTooLongError(f"Пара NLI превышает лимит {self.category.max_length} токенов.")
        with torch.inference_mode():
            logits = self.category.model(**inputs).logits
            return logits.softmax(dim=-1)[0, self.entailment_id].item()

    def _zero_shot_logits(self, text: str, hypotheses: dict[Label, str]) -> LabeledLogits[Label]:
        inputs = self.category.tokenize(
            [text] * len(hypotheses),
            text_pair=list(hypotheses.values()),
            padding=True,
            truncation="only_first",
            max_length=self.category.max_length,
        )
        logits = self.category.model(**inputs).logits[:, self.entailment_id]
        return LabeledLogits(tuple(hypotheses), logits)

    def _sentiment_logits(self, text: str) -> LabeledLogits[Sentiment]:
        inputs = self.sentiment.tokenize(
            text,
            truncation="only_first",
            max_length=self.sentiment.max_length,
        )
        logits = self.sentiment.model(**inputs).logits[0]
        return LabeledLogits(self.sentiment_labels, logits)
