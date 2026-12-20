from classifier import DocumentClassifier
from prompts import build_v2_routed
from schemas import PreparedPrompt


def prepare_prompt(text: str, classifier: DocumentClassifier) -> PreparedPrompt:
    """Classify the document locally and render both messages using the full input text."""
    classification = classifier.classify(text)
    prompt = build_v2_routed(classification)
    return PreparedPrompt(
        classification=classification,
        system_prompt=prompt.system_prompt,
        user_prompt=prompt.render(text),
    )
