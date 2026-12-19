from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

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
Sentiment = Literal["positive", "neutral", "negative", "mixed"]


class TextResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: NonEmptyText
    key_points: KeyPoints
    helpful_response: NonEmptyText


class StructuredTextResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: NonEmptyText
    category: Category
    sentiment: Sentiment
    key_points: KeyPoints
    final_answer: NonEmptyText
