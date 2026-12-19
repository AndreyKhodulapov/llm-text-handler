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

PROMPTS = {
    "v0": Prompt(SYSTEM_PROMPT, "{input_text}"),
    "v1": STRUCTURED,
}
