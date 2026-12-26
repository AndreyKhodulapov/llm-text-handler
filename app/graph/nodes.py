from collections.abc import Callable
from dataclasses import asdict

from app.core.errors import ModelResponseError
from app.graph.classification_pipeline import render_prompt
from app.graph.extraction import extract_meaning
from app.graph.prompts import build_fallback_prompt, judge_retry_hint
from app.graph.routing import InstructionLanguage, select_example
from app.graph.schemas import JudgeResult, StructuredTextResult, parse_model_json
from app.graph.self_check import JUDGE_INSTRUCTIONS, compare_sets, evaluate_nli, judge_input
from app.graph.state import GenerationClient, PipelineState
from app.models.classifier import DocumentClassifier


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
    state.instruction_language = instruction_language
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


def build_fallback(state: PipelineState) -> None:
    feedback = state.correction_feedback
    if not state.can_correct or feedback is None or state.prepared_prompt is None:
        raise ValueError("Нет доступного исправления или исходного промпта.")
    state.prepared_prompt = build_fallback_prompt(
        state.prepared_prompt, feedback=feedback, previous_response=state.raw_response,
    )
    state.generation_number = 2
    state.judge_attempt = 0
    state.judge_format_reason = None
    state.raw_response = None
    state.candidate = None
    state.self_check = None
    state.needs_judge = False
    state.step_metadata.update(generation_number=state.generation_number, force_judge=state.force_judge)
    state.step_result = f"generation={state.generation_number}, force_judge={state.force_judge}"


def _generator_failure(state: PipelineState, error: ModelResponseError) -> None:
    state.step_metadata.update(error_kind="generator_format", reason=error.reason, **error.details)
    if not state.can_correct:
        raise error
    # Keep the generator's reason and fields without retaining the exception traceback.
    state.correction_feedback = ModelResponseError(error.reason, str(error), **error.details)
    state.step_result = f"generator_format reason={error.reason}"


def generate(state: PipelineState, *, client_factory: Callable[[], GenerationClient]) -> None:
    prompt = state.prepared_prompt
    if prompt is None:
        raise ValueError("Промпт не собран.")
    try:
        state.raw_response = state.complete(
            prompt.system_prompt, prompt.user_prompt, client_factory=client_factory, role="generator"
        )
    except ModelResponseError as exc:
        _generator_failure(state, exc)
        return
    finally:
        if state.generations is not None:
            state.generations.append({
                "generation_number": state.generation_number,
                "prepared": prompt.model_dump(),
                "raw_response": state.raw_response,
            })
    state.step_result = f"calls={state.generation_calls}, chars={len(state.raw_response)}"


def validate(state: PipelineState) -> None:
    state.step_metadata["generation_number"] = state.generation_number
    if state.raw_response is None or state.prepared_prompt is None:
        raise ValueError("Нет ответа модели или промпта.")
    try:
        state.candidate = StructuredTextResult.from_response(
            state.raw_response, state.prepared_prompt.classification
        )
    except ModelResponseError as exc:
        _generator_failure(state, exc)
        return
    state.step_result = "Проверены пять полей"


def self_check(state: PipelineState, *, classifier: DocumentClassifier, threshold: float) -> None:
    state.step_metadata["generation_number"] = state.generation_number
    if state.extracted is None or state.candidate is None:
        raise ValueError("Для проверки нужны исходный текст и результат.")
    nli = evaluate_nli(
        state.extracted.text, state.candidate, entailment=classifier.entailment, threshold=threshold
    )
    state.needs_judge = state.force_judge or nli.needs_judge
    state.step_metadata.update(
        entailment=nli.scores, min_entailment=nli.min_entailment, threshold=nli.threshold,
        route="forced_judge" if state.force_judge else "low_nli" if nli.needs_judge else "nli_pass",
    )
    state.step_result = (
        f"min_entailment={nli.min_entailment}, threshold={nli.threshold}, needs_judge={state.needs_judge}"
    )
    try:
        state.step_metadata.update(asdict(compare_sets(state.extracted, state.candidate)))
    except ValueError as exc:
        # A number too long for int() must not change the route.
        state.step_metadata["diagnostic_error"] = str(exc)
    if not state.needs_judge:
        state.result = state.candidate


def judge(state: PipelineState, *, client_factory: Callable[[], GenerationClient]) -> None:
    if state.extracted is None or state.candidate is None:
        raise ValueError("Для Judge нужны исходный текст и результат.")
    payload = judge_input(state.extracted.text, state.candidate)
    instructions = JUDGE_INSTRUCTIONS
    if state.judge_format_reason is not None:
        instructions += "\n\n" + judge_retry_hint(state.judge_format_reason)
        state.judge_format_reason = None
    state.judge_attempt += 1
    state.step_metadata["judge_attempt"] = state.judge_attempt
    try:
        response = state.complete(instructions, payload, client_factory=client_factory, role="judge")
        if state.generations is not None:
            state.step_metadata["raw_response"] = response
        check = parse_model_json(JudgeResult, response)
    except ModelResponseError as exc:
        state.step_metadata.update(error_kind="judge_format", reason=exc.reason, **exc.details)
        state.judge_format_reason = exc.reason
        if not state.can_retry_judge:
            raise
        state.step_result = f"judge_format reason={exc.reason}"
        return
    state.self_check = check
    state.step_metadata.update(check.model_dump())
    if check.verdict == "FAIL":
        state.step_metadata["error_kind"] = "judge_rejected"
        if not state.can_correct:
            raise ValueError("Judge отклонил ответ.")
        state.correction_feedback = check
    else:
        state.result = state.candidate
    state.step_result = f"{check.verdict}, calls={state.judge_calls}, issues={len(check.issues)}"


def route_recovery(state: PipelineState) -> None:
    if state.can_retry_judge:
        route = "retry_judge"
    elif state.can_correct and state.correction_feedback is not None:
        route = "correct_text"
    else:
        raise ValueError("Нет доступного повтора проверки или исправления текста.")
    state.step_metadata.update(generation_number=state.generation_number, route=route)
    state.step_result = route
