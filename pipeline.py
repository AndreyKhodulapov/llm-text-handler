import logging
from collections.abc import Callable
from functools import partial

from pydantic import ValidationError

import nodes
from classifier import DocumentClassifier
from graph import END, START, PipelineGraph
from llm_client import LLMClient
from prompts import PROMPTS, Prompt
from routing import InstructionLanguage
from schemas import LegacyTextResult, format_validation_error
from settings import self_check_threshold
from state import GenerationClient, PipelineState

logger = logging.getLogger(__name__)

DEFAULT_INSTRUCTION_LANGUAGE: InstructionLanguage = "ru"


def build_pipeline(
    classifier: DocumentClassifier,
    client_factory: Callable[[], GenerationClient],
    *,
    instruction_language: InstructionLanguage = DEFAULT_INSTRUCTION_LANGUAGE,
    judge_client_factory: Callable[[], GenerationClient] | None = None,
) -> PipelineGraph[PipelineState]:
    """Share the classifier. Each run owns its state and clients."""
    threshold = self_check_threshold()
    if judge_client_factory is None:
        judge_client_factory = client_factory
    graph = PipelineGraph[PipelineState]()
    graph.add_node("extract", nodes.extract)
    graph.add_node("classify", partial(nodes.classify, classifier=classifier))
    graph.add_node("build", partial(nodes.build, instruction_language=instruction_language))
    graph.add_node("generate", partial(nodes.generate, client_factory=client_factory))
    graph.add_node("validate", nodes.validate)
    graph.add_node("self_check", partial(nodes.self_check, classifier=classifier, threshold=threshold))
    graph.add_node("judge", partial(nodes.judge, client_factory=judge_client_factory))

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "classify")
    graph.add_edge("classify", "build")
    graph.add_edge("build", "generate")
    graph.add_edge("generate", "validate")
    graph.add_edge("validate", "self_check")
    graph.add_conditional_edges("self_check", lambda state: state.needs_judge, if_true="judge", if_false=END)
    graph.add_edge("judge", END)
    return graph


def process_text(text: str, client: LLMClient, prompt: Prompt = PROMPTS["v0"]) -> LegacyTextResult:
    text = text.strip()
    if not text:
        raise ValueError("Входной текст пуст.")

    response = client.complete(prompt.system_prompt, prompt.render(text))
    try:
        return LegacyTextResult.model_validate_json(response)
    except ValidationError as exc:
        logger.debug("Ответ LLM: %r", response)
        raise ValueError(format_validation_error(exc)) from exc
