from dataclasses import dataclass

from app.core.errors import EmptyInputError
from app.models.classifier import SemanticProfile


def validate_input(text: str) -> None:
    """Check the document before creating a run, preserving its original text."""
    if not text.strip():
        raise EmptyInputError()


@dataclass(frozen=True)
class ExtractedMeaning:
    text: str
    profile: SemanticProfile
