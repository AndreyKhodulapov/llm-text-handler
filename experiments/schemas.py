from pydantic import AliasChoices, Field

from app.graph.schemas import BaseSchema, Category, KeyPoints, NonEmptyText, Sentiment


class LegacyTextResult(BaseSchema):
    summary: NonEmptyText
    category: Category | None = None
    sentiment: Sentiment | None = None
    key_points: KeyPoints
    final_answer: NonEmptyText = Field(validation_alias=AliasChoices("final_answer", "helpful_response"))
