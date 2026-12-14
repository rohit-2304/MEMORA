"""MemoryEngine facade coordinating Modules 1-5 and Embedding/Storage services."""

import logging
from typing import Optional

from app.config import Settings
from app.models.memory import CandidateMemory, MemoryRecord
from app.modules.consolidation import ConsolidationPlaceholderService
from app.modules.extraction import (
    ConversationInput,
    HybridMemoryExtractor,
    LLMJsonMemoryExtractor,
    SemanticLightweightExtractor,
)
from app.modules.feedback import FeedbackProcessor, UtilityUpdater
from app.modules.insertion import MemoryInserter
from app.modules.retrieval import MemoryRetriever, RetrievalOutput
from app.modules.storage import MemoryStorage
from app.schemas import (
    ConsolidationInspectionResponse,
    FeedbackResponse,
    HierarchyResponse,
    HierarchyTopicView,
)
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class MemoryEngine:
    """Orchestrates extraction, insertion, storage, retrieval, feedback, and consolidation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.ensure_storage_dirs()

        self.embedding_service = EmbeddingService(
            model_name=settings.embedding_model_name,
            device=settings.embedding_device,
        )
        self.storage = MemoryStorage(
            chroma_persist_dir=settings.chroma_persist_dir,
            hierarchy_db_path=settings.hierarchy_db_path,
            initial_utility_weight=settings.initial_utility_weight,
        )

        # Module 1: Extraction (lightweight CPU MiniLM baseline + optional OpenAI-compatible LLM)
        fallback_extractor = SemanticLightweightExtractor(self.embedding_service)
        llm_key = settings.llm_api_key or settings.groq_api_key
        llm_extractor = (
            LLMJsonMemoryExtractor(
                api_key=llm_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                timeout_seconds=settings.llm_timeout_seconds,
            )
            if llm_key
            else None
        )
        self.extractor = HybridMemoryExtractor(
            mode=settings.extraction_mode,
            fallback_extractor=fallback_extractor,
            llm_extractor=llm_extractor,
        )

        # Module 2: Low-cost insertion
        self.inserter = MemoryInserter(
            storage=self.storage,
            embedding_service=self.embedding_service,
            initial_utility_weight=settings.initial_utility_weight,
        )

        # Module 4: Retrieval & ranking
        self.retriever = MemoryRetriever(
            storage=self.storage,
            embedding_service=self.embedding_service,
        )

        # Module 5: Feedback
        self.feedback = FeedbackProcessor(
            storage=self.storage,
            updater=UtilityUpdater(
                learning_rate=settings.feedback_learning_rate,
                unhelpful_decay_rate=settings.unhelpful_decay_rate,
            ),
        )

        # Module 5 Extension: Consolidation placeholder
        self.consolidation = ConsolidationPlaceholderService(self.storage)

    def ingest_interaction(
        self,
        user_message: str,
        assistant_response: str = "",
        conversation_context: Optional[list[str]] = None,
        conversation_id: str = "conv_default",
    ) -> tuple[list[CandidateMemory], list[MemoryRecord], str, Optional[str], float]:
        """Run Module 1 (Extraction) -> Module 2 (Append-First Insertion)."""
        conv = ConversationInput(
            user_message=user_message,
            assistant_response=assistant_response,
            conversation_context=conversation_context or [],
            conversation_id=conversation_id,
        )
        extraction_result = self.extractor.extract_with_meta(conv)
        records, latency_ms = self.inserter.insert_batch(extraction_result.candidates)
        return (
            extraction_result.candidates,
            records,
            extraction_result.extractor_used,
            extraction_result.fallback_reason,
            latency_ms,
        )

    def insert_direct(
        self,
        candidates: list[CandidateMemory],
        utility_weights: Optional[list[Optional[float]]] = None,
    ) -> tuple[list[MemoryRecord], float]:
        """Insert pre-structured memories directly via Module 2."""
        return self.inserter.insert_batch(candidates=candidates, utility_weights=utility_weights)

    def search_memories(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        topic: Optional[str] = None,
        subtopic: Optional[str] = None,
        include_pending: bool = True,
        use_topic_routing: bool = True,
    ) -> RetrievalOutput:
        """Search and rank memories via Module 4."""
        return self.retriever.search(
            query=query,
            top_k=top_k if top_k is not None else self.settings.default_top_k,
            alpha=alpha if alpha is not None else self.settings.default_alpha,
            beta=beta if beta is not None else self.settings.default_beta,
            topic=topic,
            subtopic=subtopic,
            include_pending=include_pending,
            use_topic_routing=use_topic_routing,
        )

    def submit_feedback(
        self,
        memory_id: str,
        useful: bool,
        query: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Optional[FeedbackResponse]:
        """Apply retrieval usefulness feedback via Module 5."""
        return self.feedback.submit_feedback(
            memory_id=memory_id,
            useful=useful,
            query=query,
            note=note,
        )

    def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        return self.storage.get_memory(memory_id=memory_id, include_embedding=True)

    def list_memories(
        self,
        topic: Optional[str] = None,
        subtopic: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[MemoryRecord]:
        return self.storage.list_memories(
            topic=topic,
            subtopic=subtopic,
            status=status,
            include_embedding=False,
        )

    def get_hierarchy(self) -> HierarchyResponse:
        topics = self.storage.list_topics()
        all_subtopics = self.storage.list_subtopics()
        by_parent: dict[str, list] = {}
        for sub in all_subtopics:
            by_parent.setdefault(sub.parent_topic_id, []).append(sub)

        views = [
            HierarchyTopicView(topic=t, subtopics=by_parent.get(t.topic_id, []))
            for t in topics
        ]
        return HierarchyResponse(
            total_topics=len(topics),
            total_subtopics=len(all_subtopics),
            hierarchy=views,
        )

    def inspect_consolidation(self) -> ConsolidationInspectionResponse:
        return self.consolidation.inspect_pending()

    def reset_all(self) -> None:
        """Delete all memories, topics, and subtopics for a clean demo restart."""
        self.storage.reset()

    def health(self) -> dict:
        db_ok = self.storage.health_check()
        total = self.storage.count_memories() if db_ok else 0
        return {
            "status": "ok" if db_ok else "degraded",
            "app_name": self.settings.app_name,
            "version": self.settings.app_version,
            "vector_db_available": db_ok,
            "total_memories": total,
            "embedding_model": self.settings.embedding_model_name,
            "extraction_mode": self.settings.extraction_mode,
        }

    def close(self) -> None:
        self.storage.close()
