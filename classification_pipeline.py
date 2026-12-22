from classifier import DocumentClassifier
from prompts import build_v2_routed, example_for
from schemas import ClassificationResult, PreparedPrompt


def render_prompt(
    text: str, classification: ClassificationResult, *, example_key: str | None = None
) -> PreparedPrompt:
    prompt = build_v2_routed(classification)
    return PreparedPrompt(
        classification=classification,
        system_prompt=prompt.system_prompt + (example_for(example_key) if example_key else ""),
        user_prompt=prompt.render(text),
    )


def prepare_prompt(text: str, classifier: DocumentClassifier) -> PreparedPrompt:
    """Keep the original routed prompt without examples for classify.py."""
    return render_prompt(text, classifier.classify(text))
