from dataclasses import dataclass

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

PROMPTS = {
    "v0": Prompt(SYSTEM_PROMPT, "{input_text}"),
    "v1": STRUCTURED,
    "v2": SEMANTIC,
}
