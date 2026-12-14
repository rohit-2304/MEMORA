"""FastAPI REST endpoints for the Specialist-Model Memory Layer."""

import logging
import re
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
import httpx

from app.models.memory import CandidateMemory, MemoryRecord, MemoryStatus
from app.schemas import (
    ConsolidationInspectionResponse,
    DemoGroqChatRequest,
    DemoGroqChatResponse,
    DemoResetResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    HierarchyResponse,
    InteractionRequest,
    InteractionResponse,
    MemoryBatchCreateRequest,
    MemoryCreateRequest,
    MemoryInsertResponse,
    MemoryListResponse,
    MemorySearchRequest,
    MemorySearchResponse,
)
from app.services.memory_engine import MemoryEngine

logger = logging.getLogger(__name__)
router = APIRouter()


def get_engine(request: Request) -> MemoryEngine:
    """Dependency to fetch the initialized MemoryEngine from FastAPI app state."""
    engine: Optional[MemoryEngine] = getattr(request.app.state, "memory_engine", None)
    if engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory engine is not initialized.",
        )
    return engine


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(engine: MemoryEngine = Depends(get_engine)) -> HealthResponse:
    """Return application health and persistent vector database availability."""
    info = engine.health()
    return HealthResponse(**info)


@router.post(
    "/v1/interactions",
    response_model=InteractionResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Memory Ingestion"],
)
def ingest_interaction(
    payload: InteractionRequest,
    engine: MemoryEngine = Depends(get_engine),
) -> InteractionResponse:
    """Extract structured memories from a conversation turn and persist them as pending."""
    candidates, records, extractor_used, fallback_reason, latency_ms = engine.ingest_interaction(
        user_message=payload.user_message,
        assistant_response=payload.assistant_response,
        conversation_context=payload.conversation_context,
        conversation_id=payload.conversation_id,
    )
    return InteractionResponse(
        conversation_id=payload.conversation_id,
        extractor_used=extractor_used,
        fallback_reason=fallback_reason,
        extracted_memories=candidates,
        inserted_count=len(records),
        memory_ids=[r.memory_id for r in records],
        insertion_latency_ms=latency_ms,
    )


@router.post(
    "/v1/memories",
    response_model=MemoryInsertResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Memories"],
)
def create_memory(
    payload: MemoryCreateRequest,
    engine: MemoryEngine = Depends(get_engine),
) -> MemoryInsertResponse:
    """Insert a single structured memory directly as pending."""
    candidate = CandidateMemory(
        content=payload.content,
        memory_type=payload.memory_type,
        topic=payload.topic,
        subtopic=payload.subtopic,
        confidence=payload.confidence,
        provenance=payload.source_id,
    )
    records, latency_ms = engine.insert_direct(
        candidates=[candidate],
        utility_weights=[payload.utility_weight],
    )
    return MemoryInsertResponse(
        inserted_count=len(records),
        memory_ids=[r.memory_id for r in records],
        memories=records,
        insertion_latency_ms=latency_ms,
    )


@router.post(
    "/v1/memories/batch",
    response_model=MemoryInsertResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Memories"],
)
def create_memories_batch(
    payload: MemoryBatchCreateRequest,
    engine: MemoryEngine = Depends(get_engine),
) -> MemoryInsertResponse:
    """Insert a batch of structured memories directly as pending."""
    candidates = [
        CandidateMemory(
            content=item.content,
            memory_type=item.memory_type,
            topic=item.topic,
            subtopic=item.subtopic,
            confidence=item.confidence,
            provenance=item.source_id,
        )
        for item in payload.memories
    ]
    weights = [item.utility_weight for item in payload.memories]
    records, latency_ms = engine.insert_direct(candidates=candidates, utility_weights=weights)
    return MemoryInsertResponse(
        inserted_count=len(records),
        memory_ids=[r.memory_id for r in records],
        memories=records,
        insertion_latency_ms=latency_ms,
    )


@router.post(
    "/v1/memories/search",
    response_model=MemorySearchResponse,
    tags=["Retrieval"],
)
def search_memories(
    payload: MemorySearchRequest,
    engine: MemoryEngine = Depends(get_engine),
) -> MemorySearchResponse:
    """Search memories using semantic similarity and weighted utility ranking."""
    output = engine.search_memories(
        query=payload.query,
        top_k=payload.top_k,
        alpha=payload.alpha,
        beta=payload.beta,
        topic=payload.topic,
        subtopic=payload.subtopic,
        include_pending=payload.include_pending,
        use_topic_routing=payload.use_topic_routing,
    )
    ranking_mode = "relevance_only" if payload.beta == 0 else "relevance_plus_utility"
    return MemorySearchResponse(
        query=payload.query,
        alpha=payload.alpha,
        beta=payload.beta,
        ranking_mode=ranking_mode,
        routed_topics=output.routed_topics,
        used_fallback_search=output.used_fallback_search,
        total_results=len(output.results),
        results=output.results,
        memory_context=output.memory_context,
        retrieval_latency_ms=output.retrieval_latency_ms,
    )


@router.post(
    "/v1/memories/{memory_id}/feedback",
    response_model=FeedbackResponse,
    tags=["Feedback"],
)
def submit_memory_feedback(
    memory_id: str,
    payload: FeedbackRequest,
    engine: MemoryEngine = Depends(get_engine),
) -> FeedbackResponse:
    """Update memory, subtopic, and topic utility weights based on retrieval usefulness."""
    result = engine.submit_feedback(
        memory_id=memory_id,
        useful=payload.useful,
        query=payload.query,
        note=payload.note,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        )
    return result


@router.get(
    "/v1/memories/{memory_id}",
    response_model=MemoryRecord,
    tags=["Memories"],
)
def get_memory(
    memory_id: str,
    engine: MemoryEngine = Depends(get_engine),
) -> MemoryRecord:
    """Return full memory record and metadata by memory_id."""
    record = engine.get_memory(memory_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        )
    return record


@router.get(
    "/v1/memories",
    response_model=MemoryListResponse,
    tags=["Memories"],
)
def list_memories(
    topic: Optional[str] = Query(default=None, description="Filter by topic name."),
    subtopic: Optional[str] = Query(default=None, description="Filter by subtopic name."),
    memory_status: Optional[MemoryStatus] = Query(
        default=None,
        alias="status",
        description="Filter by lifecycle status (pending, consolidated, archived).",
    ),
    engine: MemoryEngine = Depends(get_engine),
) -> MemoryListResponse:
    """List persisted memories with optional topic, subtopic, and status filters."""
    records = engine.list_memories(
        topic=topic,
        subtopic=subtopic,
        status=memory_status.value if memory_status else None,
    )
    return MemoryListResponse(total=len(records), memories=records)


@router.get(
    "/v1/hierarchy",
    response_model=HierarchyResponse,
    tags=["Hierarchy"],
)
def get_hierarchy(engine: MemoryEngine = Depends(get_engine)) -> HierarchyResponse:
    """Return persisted Topic -> Subtopic hierarchy tree and utility weights."""
    return engine.get_hierarchy()


@router.post(
    "/v1/maintenance/consolidate",
    response_model=ConsolidationInspectionResponse,
    tags=["Maintenance"],
)
def inspect_consolidation(
    engine: MemoryEngine = Depends(get_engine),
) -> ConsolidationInspectionResponse:
    """Placeholder consolidation endpoint reporting pending memories awaiting maintenance."""
    return engine.inspect_consolidation()


@router.post(
    "/v1/demo/groq-chat",
    response_model=DemoGroqChatResponse,
    tags=["Demo Chat"],
)
def demo_groq_chat(
    payload: DemoGroqChatRequest,
    engine: MemoryEngine = Depends(get_engine),
) -> DemoGroqChatResponse:
    """Send user prompt + retrieved memory context to Groq Qwen (used by the HTML Demo UI)."""
    start = time.perf_counter()
    settings = engine.settings
    api_key = (payload.groq_api_key or "").strip() or settings.groq_api_key.strip() or settings.llm_api_key.strip()
    model_name = (payload.model or "").strip() or settings.groq_chat_model

    if not api_key:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        preview = (
            "[Demo Preview Mode - No GROQ_API_KEY configured]\n"
            "Your Memory Layer retrieved the context below and is ready to send it to Groq Qwen once "
            "you add GROQ_API_KEY in `.env` or paste a session key in the UI bar.\n\n"
            f"{payload.memory_context}"
        )
        return DemoGroqChatResponse(
            reply=preview,
            model_used=model_name,
            provider="local_preview_no_api_key",
            latency_ms=latency_ms,
            used_memory_context=bool(payload.memory_context),
            warning="GROQ_API_KEY is not set; returning local context preview.",
        )

    system_prompt = (
        "You are a helpful AI assistant connected to the MEMORA external Memory Layer middleware.\n"
        "Use the retrieved memory context below when relevant to personalize and ground your answer, "
        "without fabricating memories. Keep your reply concise (2-4 sentences).\n\n"
        f"{payload.memory_context or 'No prior memories retrieved.'}"
    )
    messages = [{"role": "system", "content": system_prompt}]
    for turn in payload.history[-4:]:
        messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": payload.user_message})

    base_url = settings.groq_base_url.rstrip("/")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body: dict = {
        "model": model_name,
        "temperature": payload.temperature,
        "max_completion_tokens": payload.max_completion_tokens,
        "messages": messages,
    }
    if "qwen" in model_name.lower():
        # Instruct mode prevents thinking-token bursts from hitting Groq's 1,000 OTPM free-tier limit
        body["reasoning_effort"] = "none"

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(f"{base_url}/chat/completions", json=body, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code if exc.response is not None else 502
        detail = exc.response.text[:350] if exc.response is not None else str(exc)
        out_status = status.HTTP_429_TOO_MANY_REQUESTS if code == 429 else status.HTTP_502_BAD_GATEWAY
        raise HTTPException(
            status_code=out_status,
            detail=f"Groq API error ({code}): {detail}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq API request failed: {exc}",
        ) from exc

    raw_reply = data["choices"][0]["message"]["content"]
    # Strip Qwen3 reasoning blocks for clean chat display if emitted
    clean_reply = re.sub(r"<think>.*?</think>", "", raw_reply, flags=re.DOTALL).strip() or raw_reply.strip()
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return DemoGroqChatResponse(
        reply=clean_reply,
        model_used=data.get("model", model_name),
        provider="groq",
        latency_ms=latency_ms,
        used_memory_context=bool(payload.memory_context),
    )


@router.post(
    "/v1/demo/reset",
    response_model=DemoResetResponse,
    tags=["Demo Chat"],
)
def reset_demo_memory(engine: MemoryEngine = Depends(get_engine)) -> DemoResetResponse:
    """Clear all stored memories and hierarchy records so a demo can start from scratch."""
    engine.reset_all()
    return DemoResetResponse(status="reset", remaining_memories=0)
