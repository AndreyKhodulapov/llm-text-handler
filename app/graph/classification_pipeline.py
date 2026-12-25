from app.graph.prompts import build_v2_routed, example_for
from app.graph.routing import InstructionLanguage
from app.graph.schemas import ClassificationResult, PreparedPrompt


def render_prompt(
    text: str,
    classification: ClassificationResult,
    *,
    example_key: str | None = None,
    instruction_language: InstructionLanguage = "en",
) -> PreparedPrompt:
    prompt = build_v2_routed(classification, instruction_language=instruction_language)
    return PreparedPrompt(
        classification=classification,
        system_prompt=prompt.system_prompt + (example_for(example_key) if example_key else ""),
        user_prompt=prompt.render(text),
    )
