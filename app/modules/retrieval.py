"""Module 4: Hierarchical Memory Retrieval and Weighted Ranking."""

from dataclasses import dataclass
import logging
import time
from typing import Optional

import numpy as np

from app.models.memory import MemoryRecord
from app.modules.storage import MemoryStorage
from app.schemas import RetrievedMemoryItem
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


@dataclass
class RetrievalOutput:
    """Result bundle produced by MemoryRetriever.search()."""

    results: list[RetrievedMemoryItem]
    routed_topics: list[str]
    used_fallback_search: bool
    memory_context: str
    retrieval_latency_ms: float

    @property
    def total_results(self) -> int:
        return len(self.results)


class MemoryRetriever:
    """Retrieves relevant memories and ranks them by semantic similarity + utility weight."""

    def __init__(
        self,
        storage: MemoryStorage,
        embedding_service: EmbeddingService,
    ) -> None:
        self.storage = storage
        self.embedding_service = embedding_service

    def search(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.8,
        beta: float = 0.2,
        topic: Optional[str] = None,
        subtopic: Optional[str] = None,
        include_pending: bool = True,
        use_topic_routing: bool = True,
    ) -> RetrievalOutput:
        """Execute semantic + hierarchical retrieval and weighted ranking."""
        start = time.perf_counter()
        query_embedding = self.embedding_service.embed_text(query)

        routed_topic_ids: list[str] = []
        routed_topic_names: list[str] = []
        used_fallback = False
        candidate_pairs: list[tuple[MemoryRecord, float]] = []

        # Fetch a broader candidate pool (3x top_k) so utility re-ranking can reorder close semantic matches
        pool_k = max(top_k * 3, 15)

        if topic or subtopic or not use_topic_routing:
            candidate_pairs = self.storage.query_similar(
                query_embedding=query_embedding,
                top_k=pool_k,
                topic=topic,
                subtopic=subtopic,
                include_pending=include_pending,
            )
        else:
            routed_topic_ids, routed_topic_names = self._identify_candidate_topics(query_embedding)
            if routed_topic_ids:
                candidate_pairs = self.storage.query_similar(
                    query_embedding=query_embedding,
                    top_k=pool_k,
                    topic_ids=routed_topic_ids,
                    include_pending=include_pending,
                )

            # Automatic fallback to broader vector search if topic routing yields too few/weak matches
            best_sim = max((sim for _, sim in candidate_pairs), default=0.0)
            if len(candidate_pairs) < top_k or best_sim < 0.35:
                used_fallback = True
                broad_pairs = self.storage.query_similar(
                    query_embedding=query_embedding,
                    top_k=pool_k,
                    include_pending=include_pending,
                )
                candidate_pairs = self._merge_candidates(candidate_pairs, broad_pairs)

        scored_items: list[RetrievedMemoryItem] = []
        for record, semantic_sim in candidate_pairs:
            sim_clamped = float(np.clip(semantic_sim, 0.0, 1.0))
            norm_util = self.normalize_utility(record.utility_weight)
            final_score = float(alpha * sim_clamped + beta * norm_util)

            scored_items.append(
                RetrievedMemoryItem(
                    memory_id=record.memory_id,
                    content=record.content,
                    memory_type=record.memory_type,
                    topic_id=record.topic_id,
                    subtopic_id=record.subtopic_id,
                    topic_name=record.topic_name,
                    subtopic_name=record.subtopic_name,
                    status=record.status,
                    semantic_similarity=round(sim_clamped, 4),
                    utility_weight=round(record.utility_weight, 4),
                    normalized_utility=round(norm_util, 4),
                    final_score=round(final_score, 4),
                    confidence=round(record.confidence, 4),
                    source_id=record.source_id,
                    created_at=record.created_at,
                )
            )

        scored_items.sort(key=lambda item: (item.final_score, item.semantic_similarity), reverse=True)
        top_items = scored_items[:top_k]
        memory_context = self._assemble_context(top_items)

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "Retrieved %d/%d memories for query='%s' (alpha=%.2f, beta=%.2f, fallback=%s) in %.2f ms",
            len(top_items),
            len(scored_items),
            query[:60],
            alpha,
            beta,
            used_fallback,
            latency_ms,
        )

        return RetrievalOutput(
            results=top_items,
            routed_topics=routed_topic_names,
            used_fallback_search=used_fallback,
            memory_context=memory_context,
            retrieval_latency_ms=latency_ms,
        )

    def _identify_candidate_topics(
        self,
        query_embedding: list[float],
        threshold: float = 0.22,
        max_topics: int = 2,
    ) -> tuple[list[str], list[str]]:
        """Identify candidate topics by embedding similarity against topic/subtopic names."""
        topics = self.storage.list_topics()
        if not topics:
            return [], []

        subtopics_by_topic: dict[str, list[str]] = {}
        for sub in self.storage.list_subtopics():
            subtopics_by_topic.setdefault(sub.parent_topic_id, []).append(sub.subtopic_name)

        topic_labels = [
            f"{t.topic_name}: {', '.join(subtopics_by_topic.get(t.topic_id, []))}"
            for t in topics
        ]
        label_vecs = self.embedding_service.embed_batch(topic_labels)
        sims = self.embedding_service.cosine_similarity_matrix(query_embedding, label_vecs)

        ranked = sorted(
            [(topics[i], float(sims[i])) for i in range(len(topics))],
            key=lambda pair: pair[1],
            reverse=True,
        )
        matched = [(t, s) for t, s in ranked[:max_topics] if s >= threshold]
        return [t.topic_id for t, _ in matched], [t.topic_name for t, _ in matched]

    @staticmethod
    def _merge_candidates(
        primary: list[tuple[MemoryRecord, float]],
        secondary: list[tuple[MemoryRecord, float]],
    ) -> list[tuple[MemoryRecord, float]]:
        by_id: dict[str, tuple[MemoryRecord, float]] = {}
        for rec, sim in primary + secondary:
            existing = by_id.get(rec.memory_id)
            if existing is None or sim > existing[1]:
                by_id[rec.memory_id] = (rec, sim)
        return list(by_id.values())

    @staticmethod
    def normalize_utility(utility_weight: float) -> float:
        """Clamp/normalize utility weight into [0.0, 1.0]."""
        return float(np.clip(utility_weight, 0.0, 1.0))

    @staticmethod
    def _assemble_context(items: list[RetrievedMemoryItem]) -> str:
        """Build a compact prompt-ready memory context block for an external LLM."""
        if not items:
            return "No relevant memories found."
        lines = ["Relevant User Memory Context:"]
        for idx, item in enumerate(items, start=1):
            lines.append(
                f"{idx}. [{item.memory_type.value} | {item.topic_name} > {item.subtopic_name} "
                f"| score={item.final_score:.3f}] {item.content}"
            )
        return "\n".join(lines)
