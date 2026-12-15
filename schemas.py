from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class TextResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: NonEmptyText
    key_points: list[NonEmptyText] = Field(min_length=3, max_length=3)
    helpful_response: NonEmptyText
