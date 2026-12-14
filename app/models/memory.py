"""Memory data models."""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MemoryType(str, Enum):
    """Supported memory categories."""

    FACT = "FACT"
    PREFERENCE = "PREFERENCE"
    DECISION = "DECISION"
    EVENT = "EVENT"
    GOAL = "GOAL"
    SKILL = "SKILL"


class MemoryStatus(str, Enum):
    """Lifecycle status of a stored memory."""

    PENDING = "pending"
    CONSOLIDATED = "consolidated"
    ARCHIVED = "archived"


class CandidateMemory(BaseModel):
    """Structured memory candidate produced by Module 1 (Extraction)."""

    content: str = Field(..., min_length=1, description="Atomic memory statement.")
    memory_type: MemoryType
    topic: str = Field(..., min_length=1, description="Top-level topic name.")
    subtopic: str = Field(..., min_length=1, description="Subtopic name under topic.")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    provenance: str = Field(default="conversation", description="Origin/provenance identifier.")


class MemoryRecord(BaseModel):
    """Persistent hierarchical memory record stored in Module 3."""

    memory_id: str
    content: str
    memory_type: MemoryType
    embedding: Optional[list[float]] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source_id: str
    topic_id: str
    subtopic_id: str
    topic_name: str
    subtopic_name: str
    utility_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    status: MemoryStatus = MemoryStatus.PENDING
