"""Subtopic data model."""

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class SubtopicRecord(BaseModel):
    """Second-level subtopic node linked to a parent Topic."""

    subtopic_id: str
    parent_topic_id: str
    subtopic_name: str
    utility_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    memory_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
