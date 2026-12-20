from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from schemas import Category, ClassificationResult, Sentiment

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


DEFAULT_MODEL_NAME = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"

CATEGORY_HYPOTHESES: dict[Category, str] = {
    "meeting": "This text is about a meeting.",
    "support": "This text is a support request.",
    "feedback": "This text is feedback.",
    "complaint": "This text is a complaint.",
    "sales": "This text is a sales inquiry.",
    "general_question": "This text is a general question.",
    "other": "This text is about another topic.",
}

SENTIMENT_HYPOTHESES: dict[Sentiment, str] = {
    "positive": "The author's sentiment is positive.",
    "neutral": "The author's sentiment is neutral.",
    "negative": "The author's sentiment is negative.",
}


@dataclass
class DocumentClassifier:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    revision: str | None

    @classmethod
    def load(cls, model_name: str = DEFAULT_MODEL_NAME) -> Self:
        """Load once at startup and reuse the instance for all documents."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = AutoModelForSequenceClassification.from_pretrained(model_name, use_safetensors=True)
        model.cpu().eval()

        # Keep the tokenizer on the same Hub revision as the weights.
        revision = model.config._commit_hash
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        return cls(model=model, tokenizer=tokenizer, revision=revision)

    def classify(self, text: str) -> ClassificationResult:
        """Score category and sentiment independently in a single NLI batch."""
        if not text.strip():
            raise ValueError("Входной текст пуст.")

        import torch

        entailment_id = self.model.config.label2id.get("entailment")
        if entailment_id is None:
            raise ValueError("В конфигурации модели отсутствует метка entailment.")

        hypotheses = [*CATEGORY_HYPOTHESES.values(), *SENTIMENT_HYPOTHESES.values()]
        inputs = self.tokenizer(
            [text] * len(hypotheses),
            text_pair=hypotheses,
            padding=True,
            truncation="only_first",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )

        with torch.inference_mode():
            logits = self.model(**inputs).logits[:, entailment_id]
            category_logits, sentiment_logits = logits.split(
                [len(CATEGORY_HYPOTHESES), len(SENTIMENT_HYPOTHESES)]
            )
            category_scores = dict(zip(CATEGORY_HYPOTHESES, category_logits.softmax(dim=0).tolist(), strict=True))
            sentiment_scores = dict(zip(SENTIMENT_HYPOTHESES, sentiment_logits.softmax(dim=0).tolist(), strict=True))

        return ClassificationResult(
            category=max(category_scores, key=category_scores.__getitem__),
            sentiment=max(sentiment_scores, key=sentiment_scores.__getitem__),
            category_scores=category_scores,
            sentiment_scores=sentiment_scores,
        )
