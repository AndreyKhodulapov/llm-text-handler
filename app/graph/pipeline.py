from collections.abc import Callable
from functools import partial

from app.core.settings import self_check_threshold
from app.graph import nodes
from app.graph.graph import END, START, PipelineGraph
from app.graph.routing import InstructionLanguage
from app.graph.state import GenerationClient, PipelineState
from app.models.classifier import DocumentClassifier

DEFAULT_INSTRUCTION_LANGUAGE: InstructionLanguage = "ru"


def build_pipeline(
    classifier: DocumentClassifier,
    client_factory: Callable[[], GenerationClient],
    *,
    instruction_language: InstructionLanguage = DEFAULT_INSTRUCTION_LANGUAGE,
    judge_client_factory: Callable[[], GenerationClient] | None = None,
    threshold: float | None = None,
) -> PipelineGraph[PipelineState]:
    """Share the classifier. Each run owns its state and clients."""
    if threshold is None:
        threshold = self_check_threshold()
    if judge_client_factory is None:
        judge_client_factory = client_factory

    def needs_correction(state: PipelineState) -> bool:
        return state.correction_feedback is not None

    def needs_judge(state: PipelineState) -> bool:
        return state.needs_judge

    def retry_judge(state: PipelineState) -> bool:
        return state.can_retry_judge

    generate = partial(nodes.generate, client_factory=client_factory)
    self_check = partial(nodes.self_check, classifier=classifier, threshold=threshold)
    judge = partial(nodes.judge, client_factory=judge_client_factory)
    graph = PipelineGraph[PipelineState]()
    graph.add_node("extract", partial(nodes.extract, classifier=classifier))
    graph.add_node("classify", nodes.classify)
    graph.add_node("build", partial(nodes.build, instruction_language=instruction_language))
    graph.add_node("generate", generate)
    graph.add_node("validate", nodes.validate)
    graph.add_node("self_check", self_check)
    graph.add_node("judge", judge)
    graph.add_node("route_recovery", nodes.route_recovery)
    graph.add_node("judge_format_retry", judge)
    graph.add_node("build_fallback", nodes.build_fallback)
    graph.add_node("regenerate", generate)
    graph.add_node("revalidate", nodes.validate)
    graph.add_node("self_check_retry", self_check)
    graph.add_node("judge_retry", judge)
    graph.add_node("judge_corrected_format_retry", judge)

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "classify")
    graph.add_edge("classify", "build")
    graph.add_edge("build", "generate")
    graph.add_conditional_edges("generate", needs_correction, if_true="build_fallback", if_false="validate")
    graph.add_conditional_edges("validate", needs_correction, if_true="build_fallback", if_false="self_check")
    graph.add_conditional_edges("self_check", needs_judge, if_true="judge", if_false=END)
    graph.add_conditional_edges("judge", lambda state: state.result is None, if_true="route_recovery", if_false=END)
    graph.add_conditional_edges("route_recovery", retry_judge, if_true="judge_format_retry", if_false="build_fallback")
    graph.add_conditional_edges("judge_format_retry", needs_correction, if_true="build_fallback", if_false=END)

    graph.add_edge("build_fallback", "regenerate")
    graph.add_edge("regenerate", "revalidate")
    graph.add_edge("revalidate", "self_check_retry")
    graph.add_conditional_edges("self_check_retry", needs_judge, if_true="judge_retry", if_false=END)
    graph.add_conditional_edges("judge_retry", retry_judge, if_true="judge_corrected_format_retry", if_false=END)
    graph.add_edge("judge_corrected_format_retry", END)
    return graph
