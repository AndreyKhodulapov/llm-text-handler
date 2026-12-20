from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from schemas import Category, ClassificationResult, Sentiment

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


CATEGORY_MODEL = "MoritzLaurer/bge-m3-zeroshot-v2.0"
CATEGORY_REVISION = "9abf1c8aaeb82a2447809c20753ed0b106b76652"
SENTIMENT_MODEL = "seara/rubert-base-cased-russian-sentiment"
SENTIMENT_REVISION = "d09619927897994a405b7a087b2bb04c5921e3f7"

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


@dataclass
class _Model:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    max_length: int

    @classmethod
    def load(cls, name: str, revision: str) -> Self:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, use_safetensors=True)
        model.cpu().eval()
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        max_length = min(tokenizer.model_max_length, model.config.max_position_embeddings)
        return cls(model=model, tokenizer=tokenizer, max_length=max_length)


@dataclass
class DocumentClassifier:
    category: _Model
    sentiment: _Model
    entailment_id: int
    sentiment_labels: tuple[Sentiment, ...]

    @classmethod
    def load(cls) -> Self:
        """Load both models once at startup and reuse them for all documents."""
        category = _Model.load(CATEGORY_MODEL, CATEGORY_REVISION)
        entailment_id = category.model.config.label2id.get("entailment")
        if entailment_id is None:
            raise ValueError("В конфигурации модели категории отсутствует метка entailment.")

        sentiment = _Model.load(SENTIMENT_MODEL, SENTIMENT_REVISION)
        config = sentiment.model.config
        labels = tuple(config.id2label[i] for i in range(config.num_labels))
        if labels != ("neutral", "positive", "negative"):
            raise ValueError(f"Неожиданные метки RuBERT: {labels}")

        return cls(category=category, sentiment=sentiment, entailment_id=entailment_id, sentiment_labels=labels)

    def classify(self, text: str) -> ClassificationResult:
        """Score category and sentiment independently from the original text."""
        if not text.strip():
            raise ValueError("Входной текст пуст.")

        import torch

        with torch.inference_mode():
            category_scores = self._classify_category(text)
            sentiment_scores = self._classify_sentiment(text)

        return ClassificationResult(
            category=max(category_scores, key=category_scores.__getitem__),
            sentiment=max(sentiment_scores, key=sentiment_scores.__getitem__),
            category_scores=category_scores,
            sentiment_scores=sentiment_scores,
        )

    def _classify_category(self, text: str) -> dict[Category, float]:
        hypotheses = list(CATEGORY_HYPOTHESES.values())
        inputs = self.category.tokenizer(
            [text] * len(hypotheses),
            text_pair=hypotheses,
            padding=True,
            truncation="only_first",
            max_length=self.category.max_length,
            return_tensors="pt",
        )
        logits = self.category.model(**inputs).logits[:, self.entailment_id]
        return dict(zip(CATEGORY_HYPOTHESES, logits.softmax(dim=0).tolist(), strict=True))

    def _classify_sentiment(self, text: str) -> dict[Sentiment, float]:
        inputs = self.sentiment.tokenizer(
            text,
            truncation="only_first",
            max_length=self.sentiment.max_length,
            return_tensors="pt",
        )
        logits = self.sentiment.model(**inputs).logits[0]
        return dict(zip(self.sentiment_labels, logits.softmax(dim=0).tolist(), strict=True))
