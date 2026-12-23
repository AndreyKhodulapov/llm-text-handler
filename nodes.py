from collections.abc import Callable
from dataclasses import asdict

from pydantic import ValidationError

from classification_pipeline import render_prompt
from classifier import DocumentClassifier
from extraction import extract_meaning
from routing import InstructionLanguage, select_example
from schemas import JudgeResult, StructuredTextResult, format_validation_error
from self_check import JUDGE_INSTRUCTIONS, compare_sets, judge_input
from state import GenerationClient, PipelineState


def extract(state: PipelineState) -> None:
    source = extract_meaning(state.text)
    state.extracted = source
    state.step_result = f"numbers={len(source.numbers)}, lemmas={len(source.lemmas)}"


def classify(state: PipelineState, *, classifier: DocumentClassifier) -> None:
    if state.extracted is None:
        raise ValueError("Нет исходного текста после extract.")
    labels = classifier.classify(state.extracted.text)
    state.classification = labels
    state.step_result = f"{labels.category} / {labels.sentiment} / {labels.intent or '—'}"
    state.step_metadata = labels.model_dump()


def build(state: PipelineState, *, instruction_language: InstructionLanguage) -> None:
    if state.extracted is None or state.classification is None:
        raise ValueError("Для промпта нужны исходный текст и метки.")
    state.example_key = select_example(state.classification)
    state.prepared_prompt = render_prompt(
        state.extracted.text,
        state.classification,
        example_key=state.example_key,
        instruction_language=instruction_language,
    )
    state.step_metadata = {
        "example_key": state.example_key,
        "instruction_language": instruction_language,
    }
    state.step_result = f"v2_routed, example={state.example_key or '—'}"


def generate(state: PipelineState, *, client_factory: Callable[[], GenerationClient]) -> None:
    prompt = state.prepared_prompt
    if prompt is None:
        raise ValueError("Промпт не собран.")
    state.raw_response = state.complete(
        prompt.system_prompt, prompt.user_prompt, client_factory=client_factory, role="generator"
    )
    state.step_result = f"calls={state.generation_calls}, chars={len(state.raw_response)}"


def validate(state: PipelineState) -> None:
    if state.raw_response is None or state.prepared_prompt is None:
        raise ValueError("Нет ответа модели или промпта.")
    try:
        state.result = StructuredTextResult.from_response(
            state.raw_response, state.prepared_prompt.classification
        )
    except ValidationError as exc:
        raise ValueError(format_validation_error(exc)) from exc
    state.step_result = "Проверены пять полей"


def self_check(state: PipelineState, *, classifier: DocumentClassifier, threshold: float) -> None:
    if state.extracted is None or state.result is None:
        raise ValueError("Для проверки нужны исходный текст и результат.")
    fields = {"summary": state.result.summary}
    fields.update({f"key_points[{i}]": point for i, point in enumerate(state.result.key_points)})
    scores = {name: classifier.entailment(state.extracted.text, text) for name, text in fields.items()}
    if not all(0 <= score <= 1 for score in scores.values()):
        raise ValueError("Некорректная оценка entailment.")
    minimum = min(scores.values())
    state.needs_judge = minimum < threshold
    state.step_metadata.update(entailment=scores, min_entailment=minimum, threshold=threshold)
    state.step_result = f"min_entailment={minimum}, threshold={threshold}, needs_judge={state.needs_judge}"
    try:
        state.step_metadata.update(asdict(compare_sets(state.extracted, state.result)))
    except ValueError as exc:
        # A number too long for int() must not change the route.
        state.step_metadata["diagnostic_error"] = str(exc)


def judge(state: PipelineState, *, client_factory: Callable[[], GenerationClient]) -> None:
    if state.extracted is None or state.result is None:
        raise ValueError("Для Judge нужны исходный текст и результат.")
    payload = judge_input(state.extracted.text, state.result)
    try:
        response = state.complete(JUDGE_INSTRUCTIONS, payload, client_factory=client_factory, role="judge")
    except Exception:
        state.step_metadata["error_kind"] = "judge_call"
        raise

    state.step_metadata["raw_response"] = response
    try:
        check = JudgeResult.model_validate_json(response)
    except ValidationError as exc:
        state.step_metadata["error_kind"] = "judge_format"
        raise ValueError(format_validation_error(exc)) from exc
    state.self_check = check
    state.step_metadata.update(check.model_dump())
    state.step_result = f"{check.verdict}, calls={state.judge_calls}, issues={len(check.issues)}"
