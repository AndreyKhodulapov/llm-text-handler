from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


DEFAULT_MODEL_NAME = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"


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
