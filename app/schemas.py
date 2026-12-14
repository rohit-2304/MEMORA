"""Pydantic API request and response schemas."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from app.models.memory import CandidateMemory, MemoryRecord, MemoryStatus, MemoryType
from app.models.subtopic import SubtopicRecord
from app.models.topic import TopicRecord


class InteractionRequest(BaseModel):
    """Input conversation turn for extraction + insertion."""

    user_message: str = Field(..., min_length=1, description="Latest user message.")
    assistant_response: str = Field(default="", description="Assistant response for context.")
    conversation_context: list[str] = Field(
        default_factory=list,
        description="Optional prior turns or context snippets.",
    )
    conversation_id: str = Field(default="conv_default", min_length=1)


class InteractionResponse(BaseModel):
    """Result of conversation extraction and append-first insertion."""

    conversation_id: str
    extractor_used: str
    fallback_reason: Optional[str] = None
    extracted_memories: list[CandidateMemory]
    inserted_count: int
    memory_ids: list[str]
    insertion_latency_ms: float


class MemoryCreateRequest(BaseModel):
    """Direct structured memory insertion request."""

    content: str = Field(..., min_length=1)
    memory_type: MemoryType = MemoryType.FACT
    topic: str = Field(default="General", min_length=1)
    subtopic: str = Field(default="General Notes", min_length=1)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    utility_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source_id: str = Field(default="direct_api", min_length=1)


class MemoryBatchCreateRequest(BaseModel):
    """Batch direct structured memory insertion request."""

    memories: list[MemoryCreateRequest] = Field(..., min_length=1)


class MemoryInsertResponse(BaseModel):
    """Response for direct memory insertion."""

    inserted_count: int
    memory_ids: list[str]
    memories: list[MemoryRecord]
    insertion_latency_ms: float


class MemorySearchRequest(BaseModel):
    """Natural-language semantic retrieval request."""

    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    alpha: float = Field(default=0.8, ge=0.0, le=1.0)
    beta: float = Field(default=0.2, ge=0.0, le=1.0)
    topic: Optional[str] = Field(default=None, description="Optional topic name filter.")
    subtopic: Optional[str] = Field(default=None, description="Optional subtopic name filter.")
    include_pending: bool = Field(default=True, description="Include pending memories in retrieval.")
    use_topic_routing: bool = Field(
        default=True,
        description="Attempt lightweight topic routing first with automatic full-vector fallback.",
    )


class RetrievedMemoryItem(BaseModel):
    """Scored memory item returned by retrieval."""

    memory_id: str
    content: str
    memory_type: MemoryType
    topic_id: str
    subtopic_id: str
    topic_name: str
    subtopic_name: str
    status: MemoryStatus
    semantic_similarity: float
    utility_weight: float
    normalized_utility: float
    final_score: float
    confidence: float
    source_id: str
    created_at: datetime


class MemorySearchResponse(BaseModel):
    """Structured search response with scores, context block, and latency."""

    query: str
    alpha: float
    beta: float
    ranking_mode: str
    routed_topics: list[str] = Field(default_factory=list)
    used_fallback_search: bool = False
    total_results: int
    results: list[RetrievedMemoryItem]
    memory_context: str
    retrieval_latency_ms: float


class FeedbackRequest(BaseModel):
    """Retrieval usefulness feedback payload."""

    useful: bool = Field(..., description="True if memory was useful; False if unhelpful.")
    query: Optional[str] = Field(default=None, description="Optional query for audit logging.")
    note: Optional[str] = Field(default=None, description="Optional caller note.")


class FeedbackResponse(BaseModel):
    """Updated utility weights after applying feedback."""

    memory_id: str
    useful: bool
    old_utility_weight: float
    new_utility_weight: float
    topic_id: str
    topic_name: str
    topic_utility_weight: float
    subtopic_id: str
    subtopic_name: str
    subtopic_utility_weight: float
    updated_at: datetime


class MemoryListResponse(BaseModel):
    """Paginated/filtered list of stored memories."""

    total: int
    memories: list[MemoryRecord]


class HierarchyTopicView(BaseModel):
    """Topic paired with its child subtopics."""

    topic: TopicRecord
    subtopics: list[SubtopicRecord]


class HierarchyResponse(BaseModel):
    """Logical hierarchy tree summary."""

    total_topics: int
    total_subtopics: int
    hierarchy: list[HierarchyTopicView]


class HealthResponse(BaseModel):
    """Application and persistence health check."""

    status: str
    app_name: str
    version: str
    vector_db_available: bool
    total_memories: int
    embedding_model: str
    extraction_mode: str


class ConsolidationInspectionResponse(BaseModel):
    """Placeholder consolidation inspection output (20% milestone)."""

    status: str
    implemented: bool = False
    message: str
    pending_count: int
    pending_by_topic: dict[str, int]
    pending_memory_ids: list[str]
    planned_operations: list[str]


class DemoChatMessage(BaseModel):
    """Single chat turn in the demo UI."""

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class DemoGroqChatRequest(BaseModel):
    """Proxy request to forward user query + retrieved memory context to Groq Qwen."""

    user_message: str = Field(..., min_length=1)
    memory_context: str = Field(default="")
    history: list[DemoChatMessage] = Field(default_factory=list)
    model: Optional[str] = Field(default=None)
    groq_api_key: Optional[str] = Field(
        default=None,
        description="Optional session key when GROQ_API_KEY is not set in server .env.",
    )
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    max_completion_tokens: int = Field(default=220, ge=32, le=1000)


class DemoGroqChatResponse(BaseModel):
    """Assistant reply from Groq Qwen (or local preview fallback if unconfigured)."""

    reply: str
    model_used: str
    provider: str
    latency_ms: float
    used_memory_context: bool
    warning: Optional[str] = None


class DemoResetResponse(BaseModel):
    """Confirmation after wiping demo memory storage."""

    status: str
    remaining_memories: int
