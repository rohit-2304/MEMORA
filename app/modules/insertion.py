"""Module 2: Low-Cost Append-First Memory Insertion."""

import logging
import time
from typing import Optional
import uuid

from app.models.memory import CandidateMemory, MemoryRecord, MemoryStatus
from app.modules.storage import MemoryStorage
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class MemoryInserter:
    """Append-first inserter that persists new memories as `pending` with minimal latency."""

    def __init__(
        self,
        storage: MemoryStorage,
        embedding_service: EmbeddingService,
        initial_utility_weight: float = 0.5,
    ) -> None:
        self.storage = storage
        self.embedding_service = embedding_service
        self.initial_utility_weight = initial_utility_weight

    def insert_one(
        self,
        candidate: CandidateMemory,
        embedding: Optional[list[float]] = None,
        utility_weight: Optional[float] = None,
    ) -> tuple[MemoryRecord, float]:
        """Insert a single candidate memory immediately as `pending`."""
        records, latency_ms = self.insert_batch(
            candidates=[candidate],
            embeddings=[embedding] if embedding is not None else None,
            utility_weights=[utility_weight] if utility_weight is not None else None,
        )
        return records[0], latency_ms

    def insert_batch(
        self,
        candidates: list[CandidateMemory],
        embeddings: Optional[list[Optional[list[float]]]] = None,
        utility_weights: Optional[list[Optional[float]]] = None,
    ) -> tuple[list[MemoryRecord], float]:
        """Insert a batch of candidate memories without synchronous consolidation."""
        start = time.perf_counter()
        if not candidates:
            return [], 0.0

        # Compute embeddings only for items that do not already have one
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        resolved_embeddings: list[Optional[list[float]]] = []

        for idx, cand in enumerate(candidates):
            provided = embeddings[idx] if embeddings and idx < len(embeddings) else None
            resolved_embeddings.append(provided)
            if provided is None:
                missing_indices.append(idx)
                missing_texts.append(cand.content)

        if missing_texts:
            computed = self.embedding_service.embed_batch(missing_texts)
            for idx, vec in zip(missing_indices, computed):
                resolved_embeddings[idx] = vec

        records: list[MemoryRecord] = []
        for idx, cand in enumerate(candidates):
            topic_rec, subtopic_rec = self.storage.ensure_hierarchy(
                topic_name=cand.topic,
                subtopic_name=cand.subtopic,
                increment_count=1,
            )
            chosen_utility = (
                utility_weights[idx]
                if utility_weights and idx < len(utility_weights) and utility_weights[idx] is not None
                else self.initial_utility_weight
            )
            record = MemoryRecord(
                memory_id=f"mem_{uuid.uuid4().hex[:12]}",
                content=cand.content.strip(),
                memory_type=cand.memory_type,
                embedding=resolved_embeddings[idx],
                source_id=cand.provenance,
                topic_id=topic_rec.topic_id,
                subtopic_id=subtopic_rec.subtopic_id,
                topic_name=topic_rec.topic_name,
                subtopic_name=subtopic_rec.subtopic_name,
                utility_weight=float(chosen_utility),
                confidence=float(cand.confidence),
                # Mark every new record as `pending` so insertion stays fast and non-blocking,
                # while keeping it immediately searchable by Module 4.
                status=MemoryStatus.PENDING,
            )
            records.append(record)

        self.storage.upsert_memories(records)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "Inserted %d pending memory record(s) in %.2f ms",
            len(records),
            latency_ms,
        )
        return records, latency_ms
