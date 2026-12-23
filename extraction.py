import re
from dataclasses import dataclass
from functools import cache

from pymorphy3 import MorphAnalyzer


class EmptyInputError(ValueError):
    def __init__(self) -> None:
        super().__init__("Входной текст не должен быть пустым")


def validate_input(text: str) -> None:
    """Check the document before creating a run, preserving its original text."""
    if not text.strip():
        raise EmptyInputError()


# Keep negations such as "не", "нет" and "без" for the self-check.
_STOP_WORDS = frozenset({
    "а", "бы", "в", "для", "до", "же", "за", "и", "из", "или", "к", "ли",
    "на", "но", "о", "об", "от", "по", "под", "при", "с", "у", "что", "чтобы",
    "a", "an", "and", "at", "by", "for", "from", "in", "of", "on", "or",
    "the", "to", "with",
})


@dataclass(frozen=True)
class ExtractedMeaning:
    text: str
    numbers: frozenset[int]
    lemmas: frozenset[str]


@cache
def _morph() -> MorphAnalyzer:
    return MorphAnalyzer()


def _extract_numbers(text: str) -> frozenset[int]:
    return frozenset(int(digits) for digits in re.findall(r"\d+", text))


def _extract_lemmas(text: str) -> frozenset[str]:
    words = set(re.findall(r"[а-яё]+|[a-z]+", text.lower()))
    lemmas = set()
    for word in words:
        lemma = word if word.isascii() else _morph().parse(word)[0].normal_form
        if lemma not in _STOP_WORDS:
            lemmas.add(lemma)
    return frozenset(lemmas)


def extract_meaning(text: str) -> ExtractedMeaning:
    """Keep the original document alongside the sets used for self-checking."""
    validate_input(text)

    return ExtractedMeaning(
        text=text,
        numbers=_extract_numbers(text),
        lemmas=_extract_lemmas(text),
    )
