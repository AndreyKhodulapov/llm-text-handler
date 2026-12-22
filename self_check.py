from dataclasses import dataclass
from typing import Literal

from extraction import ExtractedMeaning, extract_meaning
from schemas import StructuredTextResult

type Decision = Literal["PASS", "REVIEW", "REJECT"]


@dataclass(frozen=True)
class SelfCheckResult:
    added_numbers: tuple[int, ...]
    missing_numbers: tuple[int, ...]
    common_lemmas: tuple[str, ...]
    precision: float | None
    recall: float | None
    jaccard: float | None
    decision: Decision
    reason: str


def check_result(source: ExtractedMeaning, result: StructuredTextResult) -> SelfCheckResult:
    """Compare only factual fields. Advice in final_answer can introduce new details."""
    answer = extract_meaning(" ".join([result.summary, *result.key_points]))
    added = answer.numbers - source.numbers
    missing = source.numbers - answer.numbers
    common = source.lemmas & answer.lemmas
    union = source.lemmas | answer.lemmas
    decision: Decision
    if added:
        decision, reason = "REJECT", "В ответе появились новые числа."
    elif source.lemmas and answer.lemmas and not common:
        decision, reason = "REJECT", "У исходника и ответа нет общих лемм."
    elif missing:
        decision, reason = "REVIEW", "В ответе пропущены числа исходника."
    elif not common:
        decision, reason = "REVIEW", "Недостаточно лемм для сравнения."
    elif common != union:
        # Until the experiment calibrates paraphrase thresholds, only exact matches pass.
        decision, reason = "REVIEW", "Леммы совпадают частично. Порог ещё не выбран."
    else:
        decision, reason = "PASS", "Множества чисел и лемм совпали."
    return SelfCheckResult(
        added_numbers=tuple(sorted(added)),
        missing_numbers=tuple(sorted(missing)),
        common_lemmas=tuple(sorted(common)),
        precision=len(common) / len(answer.lemmas) if answer.lemmas else None,
        recall=len(common) / len(source.lemmas) if source.lemmas else None,
        jaccard=len(common) / len(union) if union else None,
        decision=decision,
        reason=reason,
    )
