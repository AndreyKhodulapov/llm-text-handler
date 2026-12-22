from dataclasses import dataclass

from schemas import Category, ClassificationResult, Sentiment


CATEGORY_INSTRUCTIONS: dict[Category, str] = {
    "meeting": (
        "Preserve decisions, who is responsible for each task, and deadlines. "
        "Distinguish tentative plans from confirmed commitments."
    ),
    "support": (
        "Account for what the user already tried and the results. "
        "If they ask for help troubleshooting, suggest a next step they can take. "
        "Do not promise to check their inbox or change the status of a request."
    ),
    "feedback": (
        "Reflect the specific strengths, shortcomings, and suggested improvements "
        "the user mentions. Preserve mixed feedback."
    ),
    "complaint": (
        "Acknowledge the problem and its impact. Address the remedy the user requests "
        "and, where useful, suggest a practical way to pursue it without promising an outcome."
    ),
    "sales": (
        "Use the user's requirements and budget to guide the recommendation. "
        "Flag missing details that affect the choice. Do not invent prices, discounts, or terms."
    ),
    "general_question": (
        "Answer the question directly. Tailor the explanation to the user's context "
        "and level of knowledge."
    ),
    "other": (
        "Follow the user's explicit request and preserve the details and constraints "
        "that matter to it. If there is no request, convey the main information without inventing a task."
    ),
}

SENTIMENT_INSTRUCTIONS: dict[Sentiment, str] = {
    "positive": "Acknowledge what the user appreciated without exaggerating their praise.",
    "neutral": "Use a calm, matter-of-fact tone and get to the point.",
    "negative": "Acknowledge the inconvenience the user describes without downplaying their concerns.",
}

EXAMPLE_BY_ROUTE = {
    ("meeting", "neutral"): "meeting",
    ("support", "neutral"): "support",
}


def select_example(classification: ClassificationResult) -> str | None:
    return EXAMPLE_BY_ROUTE.get((classification.category, classification.sentiment))


@dataclass(frozen=True)
class RouteInstructions:
    category_instructions: str
    sentiment_instructions: str


def select_instructions(classification: ClassificationResult) -> RouteInstructions:
    return RouteInstructions(
        category_instructions=CATEGORY_INSTRUCTIONS[classification.category],
        sentiment_instructions=SENTIMENT_INSTRUCTIONS[classification.sentiment],
    )
