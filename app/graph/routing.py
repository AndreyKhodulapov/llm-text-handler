from dataclasses import dataclass
from typing import Literal

from app.graph.schemas import Category, ClassificationResult, Sentiment

InstructionLanguage = Literal["en", "ru"]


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

CATEGORY_INSTRUCTIONS_RU: dict[Category, str] = {
    "meeting": (
        "Сохрани принятые решения, ответственных за каждую задачу и сроки. "
        "Отличай предварительные планы от подтверждённых обязательств."
    ),
    "support": (
        "Учти, что пользователь уже пробовал и с каким результатом. "
        "Если он просит помочь устранить неполадку, предложи следующий шаг, который он может выполнить. "
        "Не обещай проверить его почту или изменить статус заявки."
    ),
    "feedback": (
        "Отрази конкретные достоинства, недостатки и предложения по улучшению, которые упомянул пользователь. "
        "Если в отзыве есть и похвала, и критика, сохрани обе оценки."
    ),
    "complaint": (
        "Признай проблему и её последствия. Учти, какого решения добивается пользователь. "
        "Если уместно, предложи практический способ добиться этого решения, не обещая результата."
    ),
    "sales": (
        "При выборе рекомендации учитывай требования и бюджет пользователя. "
        "Укажи, каких данных не хватает для выбора. Не выдумывай цены, скидки или условия."
    ),
    "general_question": (
        "Ответь на вопрос прямо. Учитывай ситуацию пользователя и уровень его знаний."
    ),
    "other": (
        "Выполни явную просьбу пользователя и сохрани важные для неё детали и ограничения. "
        "Если просьбы нет, передай основную информацию, не придумывая задачу."
    ),
}

SENTIMENT_INSTRUCTIONS_RU: dict[Sentiment, str] = {
    "positive": "Отметь, что понравилось пользователю, не преувеличивая его похвалу.",
    "neutral": "Пиши спокойно и по существу, сразу переходи к делу.",
    "negative": "Признай описанные пользователем неудобства, не преуменьшая его опасений.",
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


def select_instructions(
    classification: ClassificationResult, *, instruction_language: InstructionLanguage = "en"
) -> RouteInstructions:
    if instruction_language == "ru":
        categories, sentiments = CATEGORY_INSTRUCTIONS_RU, SENTIMENT_INSTRUCTIONS_RU
    elif instruction_language == "en":
        categories, sentiments = CATEGORY_INSTRUCTIONS, SENTIMENT_INSTRUCTIONS
    else:
        raise ValueError(f"Неизвестный язык инструкций: {instruction_language}")
    return RouteInstructions(
        category_instructions=categories[classification.category],
        sentiment_instructions=sentiments[classification.sentiment],
    )
