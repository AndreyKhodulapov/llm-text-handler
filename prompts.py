import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from routing import InstructionLanguage, select_instructions
from schemas import ClassificationResult, TextResult

EXAMPLES = Path(__file__).resolve().parent / "experiments/routing/examples.json"


def example_block(example: dict) -> str:
    answer = TextResult.model_validate(example["output"])
    fields = (answer.summary, *answer.key_points, answer.helpful_response)
    if any(len(s.split()) > n for s, n in zip(fields, (40, 20, 20, 20, 60))):
        raise ValueError("Example exceeds V2 word limits")
    return f'\n\nПример входа\n{example["input"]}\n\nПример ответа\n{answer.model_dump_json()}'


@cache
def example_for(key: str) -> str:
    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    return example_block(examples[key])


SYSTEM_PROMPT = """Обработай пользовательский текст. Верни только JSON-объект:
{"summary": "краткое резюме", "key_points": ["мысль 1", "мысль 2", "мысль 3"], "helpful_response": "короткий полезный ответ"}
Пиши на языке исходного текста и не выдумывай факты.
"""


@dataclass(frozen=True)
class Prompt:
    system_prompt: str
    user_template: str

    def render(self, text: str) -> str:
        return self.user_template.format(input_text=text)


STRUCTURED = Prompt(
    system_prompt="""Process the text inside <user_input> and return only one valid JSON object.
Use exactly these three keys:
- "summary": a non-empty string of at most 40 words.
- "key_points": an array of exactly three non-empty strings, each at most 20 words.
- "helpful_response": a short, helpful reply of at most 60 words as a non-empty string.

Keep the keys in English. Write all values in the language of the original user input.
Do not invent facts. Do not include Markdown fences or text outside the JSON object.""",
    user_template="""Analyze the following text and respond in its language.

<user_input>
{input_text}
</user_input>""",
)

SEMANTIC = Prompt(
    system_prompt=STRUCTURED.system_prompt + """

Use the fields for different purposes:
- "summary": State the main situation and the user's goal using only the input.
- "key_points": Select three distinct, important details from the input. Prefer specific facts over repeating the summary.
- "helpful_response": Address the user's request directly. Put any new advice or questions only here. Do not claim or promise actions outside this chat.

Preserve who must do what and by when. Keep preliminary and final dates distinct.
Retain what the user already tried and the outcome. Keep hypotheses and unknowns explicit.
Do not infer a cause from timing or turn a request into a completed action.""",
    user_template=STRUCTURED.user_template,
)

SEMANTIC_RU = Prompt(
    system_prompt="""Обработай текст внутри <user_input> и верни только один корректный JSON-объект.
Используй ровно три ключа:
- "summary": непустая строка до 40 слов.
- "key_points": массив ровно из трёх непустых строк до 20 слов каждая.
- "helpful_response": короткий полезный ответ в виде непустой строки до 60 слов.

Оставь ключи на английском языке. Все текстовые значения пиши на языке исходного текста.
Если пользователь явно указал язык ответа, используй его. Сохраняй исходное написание имён, технических терминов и цитат.
Не выдумывай факты. Не добавляй разметку Markdown или текст за пределами JSON-объекта.

У каждого поля своя задача:
- "summary": опиши основную ситуацию и цель пользователя, опираясь только на исходный текст.
- "key_points": выбери три разные важные детали из исходного текста. Отдай предпочтение конкретным фактам, избегай повторения резюме.
- "helpful_response": ответь прямо на запрос пользователя. Новые советы и вопросы помещай только сюда. Не утверждай, что выполнил действия за пределами чата, и не обещай их выполнить.

Укажи, кто что должен сделать и к какому сроку. Различай предварительные и окончательные даты.
Сохрани сведения о прошлых попытках пользователя и их результатах. Явно обозначь предположения и то, что остаётся неизвестным.
Не делай вывод о причине по одной лишь последовательности событий. Не выдавай просьбу за выполненное действие.""",
    user_template="""Проанализируй следующий текст и ответь на его языке, если пользователь явно не попросил другой язык.

<user_input>
{input_text}
</user_input>""",
)

PRIORITIZED = Prompt(
    system_prompt="""You are a text processing assistant.

Return only a valid JSON object with exactly three fields:
- "summary": a string with the main situation and goal, up to 40 words.
- "key_points": an array of exactly three distinct factual strings, up to 20 words each.
- "helpful_response": a directly usable reply as a string, up to 60 words.

Follow these rules in order of priority:

1. Accuracy
Use only the input as evidence. Preserve exact numbers, dates, responsibilities and conditions.
Keep unknowns and hypotheses explicit. Never claim external access or promise outside actions.

2. Relevance
Prioritize details that affect the user's goal. Avoid unnecessary personal identifiers and repetition.
Keep new advice and questions in "helpful_response" only.

3. Usefulness
Give the user something immediately usable. Preserve their request and account for prior attempts and outcomes.

Write all values in the language of the input. Keep JSON keys in English.""",
    user_template=SEMANTIC.user_template,
)

PROMPTS = {
    "v0": Prompt(SYSTEM_PROMPT, "{input_text}"),
    "v1": STRUCTURED,
    "v2": SEMANTIC,
    "v3": PRIORITIZED,
}

_ROUTING_TEMPLATE = """Follow these additional instructions for "helpful_response".

{category_instructions}

{sentiment_instructions}

Preserve the user's explicit request and all relevant facts.
If the user asks for a draft, write it in "helpful_response"."""


_ROUTING_TEMPLATE_RU = """При составлении "helpful_response" следуй дополнительным инструкциям.

{category_instructions}

{sentiment_instructions}

Сохрани явную просьбу пользователя и все факты, которые имеют к ней отношение.
Если пользователь просит подготовить черновик, напиши его в "helpful_response"."""


def build_v2_routed(
    classification: ClassificationResult,
    *,
    instruction_language: InstructionLanguage = "en",
    number_guidance: bool = False,
) -> Prompt:
    """Build a document-specific V2 prompt from the local classification."""
    instructions = select_instructions(classification, instruction_language=instruction_language)
    if instruction_language == "ru":
        base, template = SEMANTIC_RU, _ROUTING_TEMPLATE_RU
    else:
        base, template = SEMANTIC, _ROUTING_TEMPLATE
    guidance = template.format(
        category_instructions=instructions.category_instructions,
        sentiment_instructions=instructions.sentiment_instructions,
    )
    if number_guidance:
        guidance += "\n\n" + (
            "Если упоминаешь число, дату, процент или диапазон, скопируй значение из исходного текста "
            "без изменений. Сохрани единицы измерения и проверь, к какому факту относится значение."
            if instruction_language == "ru"
            else "When citing a number, date, percentage or range, copy the value exactly as written "
            "in the input. Preserve the units and check which fact the value refers to."
        )
    return Prompt(
        system_prompt=base.system_prompt + "\n\n" + guidance,
        user_template=base.user_template,
    )
