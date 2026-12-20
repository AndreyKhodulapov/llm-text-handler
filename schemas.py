from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
KeyPoints = Annotated[list[NonEmptyText], Field(min_length=3, max_length=3)]

Category = Literal[
    "meeting",
    "support",
    "feedback",
    "complaint",
    "sales",
    "general_question",
    "other",
]
Sentiment = Literal["positive", "neutral", "negative"]


class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClassificationResult(BaseSchema):
    category: Category
    sentiment: Sentiment
    category_scores: dict[Category, float]
    sentiment_scores: dict[Sentiment, float]


class PreparedPrompt(BaseSchema):
    classification: ClassificationResult
    system_prompt: NonEmptyText
    user_prompt: NonEmptyText


class TextResult(BaseSchema):
    summary: NonEmptyText
    key_points: KeyPoints
    helpful_response: NonEmptyText


class StructuredTextResult(BaseSchema):
    summary: NonEmptyText
    category: Category | None = None
    sentiment: Sentiment | None = None
    key_points: KeyPoints
    final_answer: NonEmptyText = Field(validation_alias=AliasChoices("final_answer", "helpful_response"))
