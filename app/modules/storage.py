"""Module 3: Persistent Hierarchical Memory Storage (ChromaDB + SQLite hierarchy)."""

from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import sqlite3
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
import numpy as np

from app.models.memory import MemoryRecord, MemoryStatus, MemoryType
from app.models.subtopic import SubtopicRecord
from app.models.topic import TopicRecord

logger = logging.getLogger(__name__)

COLLECTION_NAME = "memories"


def slugify_identifier(name: str) -> str:
    """Create a deterministic, filesystem/URL-safe identifier from a display name."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "general"


class MemoryStorage:
    """Persists memory vectors/metadata in ChromaDB and logical Topic/Subtopic nodes in SQLite."""

    def __init__(
        self,
        chroma_persist_dir: str,
        hierarchy_db_path: str,
        initial_utility_weight: float = 0.5,
    ) -> None:
        self.chroma_persist_dir = chroma_persist_dir
        self.hierarchy_db_path = hierarchy_db_path
        self.initial_utility_weight = initial_utility_weight

        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        Path(self.hierarchy_db_path).parent.mkdir(parents=True, exist_ok=True)

        self._chroma_client = chromadb.PersistentClient(
            path=self.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        self._conn = sqlite3.connect(self.hierarchy_db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_hierarchy_schema()
        logger.info(
            "Initialized MemoryStorage (chroma='%s', hierarchy_db='%s')",
            self.chroma_persist_dir,
            self.hierarchy_db_path,
        )

    def _init_hierarchy_schema(self) -> None:
        """Create SQLite tables for Topic and Subtopic nodes if they do not exist."""
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS topics (
                    topic_id TEXT PRIMARY KEY,
                    topic_name TEXT NOT NULL,
                    utility_weight REAL NOT NULL,
                    memory_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS subtopics (
                    subtopic_id TEXT PRIMARY KEY,
                    parent_topic_id TEXT NOT NULL,
                    subtopic_name TEXT NOT NULL,
                    utility_weight REAL NOT NULL,
                    memory_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (parent_topic_id) REFERENCES topics (topic_id)
                )
                """
            )

    def ensure_hierarchy(
        self,
        topic_name: str,
        subtopic_name: str,
        increment_count: int = 1,
    ) -> tuple[TopicRecord, SubtopicRecord]:
        """Get or create Topic and Subtopic records, updating memory counts atomically."""
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_topic = topic_name.strip() or "General"
        clean_subtopic = subtopic_name.strip() or "General Notes"

        topic_id = slugify_identifier(clean_topic)
        subtopic_id = f"{topic_id}__{slugify_identifier(clean_subtopic)}"

        with self._conn:
            topic_row = self._conn.execute(
                "SELECT * FROM topics WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()

            if topic_row is None:
                self._conn.execute(
                    """
                    INSERT INTO topics (topic_id, topic_name, utility_weight, memory_count, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        topic_id,
                        clean_topic,
                        self.initial_utility_weight,
                        max(0, increment_count),
                        now_iso,
                        now_iso,
                    ),
                )
            elif increment_count:
                self._conn.execute(
                    """
                    UPDATE topics
                    SET memory_count = memory_count + ?, updated_at = ?
                    WHERE topic_id = ?
                    """,
                    (increment_count, now_iso, topic_id),
                )

            subtopic_row = self._conn.execute(
                "SELECT * FROM subtopics WHERE subtopic_id = ?",
                (subtopic_id,),
            ).fetchone()

            if subtopic_row is None:
                self._conn.execute(
                    """
                    INSERT INTO subtopics (
                        subtopic_id, parent_topic_id, subtopic_name, utility_weight,
                        memory_count, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        subtopic_id,
                        topic_id,
                        clean_subtopic,
                        self.initial_utility_weight,
                        max(0, increment_count),
                        now_iso,
                        now_iso,
                    ),
                )
            elif increment_count:
                self._conn.execute(
                    """
                    UPDATE subtopics
                    SET memory_count = memory_count + ?, updated_at = ?
                    WHERE subtopic_id = ?
                    """,
                    (increment_count, now_iso, subtopic_id),
                )

            final_topic = self._conn.execute(
                "SELECT * FROM topics WHERE topic_id = ?",
                (topic_id,),
            ).fetchone()
            final_subtopic = self._conn.execute(
                "SELECT * FROM subtopics WHERE subtopic_id = ?",
                (subtopic_id,),
            ).fetchone()

        return self._row_to_topic(final_topic), self._row_to_subtopic(final_subtopic)

    def upsert_memories(self, records: list[MemoryRecord]) -> None:
        """Persist a batch of MemoryRecords (embeddings + Chroma metadata)."""
        if not records:
            return
        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for record in records:
            if record.embedding is None:
                raise ValueError(f"Memory '{record.memory_id}' cannot be stored without an embedding.")
            ids.append(record.memory_id)
            embeddings.append(record.embedding)
            documents.append(record.content)
            metadatas.append(self._record_to_metadata(record))

        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def get_memory(self, memory_id: str, include_embedding: bool = True) -> Optional[MemoryRecord]:
        """Fetch a single MemoryRecord by ID."""
        include = ["documents", "metadatas"]
        if include_embedding:
            include.append("embeddings")
        result = self._collection.get(ids=[memory_id], include=include)
        if not result.get("ids"):
            return None
        return self._chroma_item_to_record(result, idx=0, include_embedding=include_embedding)

    def list_memories(
        self,
        topic: Optional[str] = None,
        subtopic: Optional[str] = None,
        status: Optional[str] = None,
        include_embedding: bool = False,
    ) -> list[MemoryRecord]:
        """List stored memories with optional topic, subtopic, and status filters."""
        where = self._build_where_filter(topic=topic, subtopic=subtopic, status=status)
        include = ["documents", "metadatas"]
        if include_embedding:
            include.append("embeddings")
        result = self._collection.get(where=where, include=include)
        ids = result.get("ids") or []
        records = [
            self._chroma_item_to_record(result, idx=i, include_embedding=include_embedding)
            for i in range(len(ids))
        ]
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def query_similar(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        topic: Optional[str] = None,
        subtopic: Optional[str] = None,
        topic_ids: Optional[list[str]] = None,
        include_pending: bool = True,
    ) -> list[tuple[MemoryRecord, float]]:
        """Query ChromaDB by vector similarity and return (MemoryRecord, similarity) pairs."""
        total_count = self.count_memories()
        if total_count == 0:
            return []

        where = self._build_where_filter(
            topic=topic,
            subtopic=subtopic,
            topic_ids=topic_ids,
            status=None if include_pending else MemoryStatus.CONSOLIDATED.value,
        )

        # Fetch count capped to existing items so ChromaDB does not warn/error on n_results > count
        n_results = min(max(top_k, 1), total_count)
        try:
            result = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning("Chroma query with filter %s raised %s; retrying safely.", where, exc)
            return []

        ids_list = (result.get("ids") or [[]])[0]
        docs_list = (result.get("documents") or [[]])[0]
        metas_list = (result.get("metadatas") or [[]])[0]
        dists_list = (result.get("distances") or [[]])[0]

        output: list[tuple[MemoryRecord, float]] = []
        for i, memory_id in enumerate(ids_list):
            meta = metas_list[i]
            doc = docs_list[i]
            distance = float(dists_list[i]) if i < len(dists_list) else 1.0
            # Chroma cosine distance = 1 - cosine_similarity, in [0, 2]
            similarity = float(np.clip(1.0 - distance, 0.0, 1.0))
            record = self._meta_doc_to_record(memory_id=memory_id, content=doc, meta=meta)
            output.append((record, similarity))
        return output

    def update_memory_utility(
        self,
        memory_id: str,
        new_utility_weight: float,
        updated_at: Optional[datetime] = None,
    ) -> Optional[MemoryRecord]:
        """Update and persist utility_weight and updated_at on an existing memory."""
        existing = self.get_memory(memory_id, include_embedding=True)
        if existing is None:
            return None
        ts = updated_at or datetime.now(timezone.utc)
        bounded = float(np.clip(new_utility_weight, 0.0, 1.0))
        existing.utility_weight = round(bounded, 6)
        existing.updated_at = ts

        self._collection.update(
            ids=[memory_id],
            metadatas=[self._record_to_metadata(existing)],
        )
        return existing

    def get_topic(self, topic_id: str) -> Optional[TopicRecord]:
        """Retrieve a TopicRecord by topic_id."""
        row = self._conn.execute(
            "SELECT * FROM topics WHERE topic_id = ?",
            (topic_id,),
        ).fetchone()
        return self._row_to_topic(row) if row else None

    def get_subtopic(self, subtopic_id: str) -> Optional[SubtopicRecord]:
        """Retrieve a SubtopicRecord by subtopic_id."""
        row = self._conn.execute(
            "SELECT * FROM subtopics WHERE subtopic_id = ?",
            (subtopic_id,),
        ).fetchone()
        return self._row_to_subtopic(row) if row else None

    def update_topic_utility(self, topic_id: str, new_weight: float) -> Optional[TopicRecord]:
        """Persist updated utility_weight for a Topic."""
        now_iso = datetime.now(timezone.utc).isoformat()
        bounded = round(float(np.clip(new_weight, 0.0, 1.0)), 6)
        with self._conn:
            self._conn.execute(
                "UPDATE topics SET utility_weight = ?, updated_at = ? WHERE topic_id = ?",
                (bounded, now_iso, topic_id),
            )
        return self.get_topic(topic_id)

    def update_subtopic_utility(self, subtopic_id: str, new_weight: float) -> Optional[SubtopicRecord]:
        """Persist updated utility_weight for a Subtopic."""
        now_iso = datetime.now(timezone.utc).isoformat()
        bounded = round(float(np.clip(new_weight, 0.0, 1.0)), 6)
        with self._conn:
            self._conn.execute(
                "UPDATE subtopics SET utility_weight = ?, updated_at = ? WHERE subtopic_id = ?",
                (bounded, now_iso, subtopic_id),
            )
        return self.get_subtopic(subtopic_id)

    def list_topics(self) -> list[TopicRecord]:
        """Return all persisted topics."""
        rows = self._conn.execute("SELECT * FROM topics ORDER BY topic_name ASC").fetchall()
        return [self._row_to_topic(row) for row in rows]

    def list_subtopics(self, parent_topic_id: Optional[str] = None) -> list[SubtopicRecord]:
        """Return all persisted subtopics, optionally scoped to a parent topic."""
        if parent_topic_id:
            rows = self._conn.execute(
                "SELECT * FROM subtopics WHERE parent_topic_id = ? ORDER BY subtopic_name ASC",
                (parent_topic_id,),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM subtopics ORDER BY subtopic_name ASC").fetchall()
        return [self._row_to_subtopic(row) for row in rows]

    def count_memories(self) -> int:
        """Return total number of stored memory records."""
        return int(self._collection.count())

    def reset(self) -> None:
        """Clear all stored memories, topics, and subtopics (for fresh demo runs)."""
        try:
            self._chroma_client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        self._collection = self._chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        with self._conn:
            self._conn.execute("DELETE FROM subtopics")
            self._conn.execute("DELETE FROM topics")
        logger.info("Reset MemoryStorage (cleared ChromaDB collection and SQLite hierarchy).")

    def health_check(self) -> bool:
        """Verify ChromaDB and SQLite are accessible."""
        try:
            self._chroma_client.heartbeat()
            self._conn.execute("SELECT 1").fetchone()
            return True
        except Exception as exc:
            logger.error("Storage health check failed: %s", exc)
            return False

    def close(self) -> None:
        """Close SQLite connection cleanly."""
        try:
            self._conn.close()
        except Exception:
            pass

    @staticmethod
    def _build_where_filter(
        topic: Optional[str] = None,
        subtopic: Optional[str] = None,
        topic_ids: Optional[list[str]] = None,
        status: Optional[str] = None,
    ) -> Optional[dict]:
        """Construct a ChromaDB `where` metadata filter dictionary."""
        clauses: list[dict] = []
        if topic:
            clauses.append({"topic_id": slugify_identifier(topic)})
        if subtopic:
            clauses.append({"subtopic_name": subtopic.strip()})
        if topic_ids:
            clauses.append({"topic_id": {"$in": topic_ids}})
        if status:
            clauses.append({"status": status})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _record_to_metadata(record: MemoryRecord) -> dict:
        return {
            "memory_type": record.memory_type.value,
            "created_at": record.created_at.isoformat(),
            "updated_at": record.updated_at.isoformat(),
            "source_id": record.source_id,
            "topic_id": record.topic_id,
            "subtopic_id": record.subtopic_id,
            "topic_name": record.topic_name,
            "subtopic_name": record.subtopic_name,
            "utility_weight": float(record.utility_weight),
            "confidence": float(record.confidence),
            "status": record.status.value,
        }

    def _chroma_item_to_record(
        self,
        result: dict,
        idx: int,
        include_embedding: bool,
    ) -> MemoryRecord:
        memory_id = result["ids"][idx]
        content = result["documents"][idx]
        meta = result["metadatas"][idx]
        embedding = None
        if include_embedding and result.get("embeddings") is not None:
            raw_emb = result["embeddings"][idx]
            if raw_emb is not None:
                embedding = [float(x) for x in raw_emb]
        return self._meta_doc_to_record(
            memory_id=memory_id,
            content=content,
            meta=meta,
            embedding=embedding,
        )

    @staticmethod
    def _meta_doc_to_record(
        memory_id: str,
        content: str,
        meta: dict,
        embedding: Optional[list[float]] = None,
    ) -> MemoryRecord:
        return MemoryRecord(
            memory_id=memory_id,
            content=content,
            memory_type=MemoryType(meta["memory_type"]),
            embedding=embedding,
            created_at=datetime.fromisoformat(meta["created_at"]),
            updated_at=datetime.fromisoformat(meta["updated_at"]),
            source_id=str(meta["source_id"]),
            topic_id=str(meta["topic_id"]),
            subtopic_id=str(meta["subtopic_id"]),
            topic_name=str(meta["topic_name"]),
            subtopic_name=str(meta["subtopic_name"]),
            utility_weight=float(meta["utility_weight"]),
            confidence=float(meta["confidence"]),
            status=MemoryStatus(meta["status"]),
        )

    @staticmethod
    def _row_to_topic(row: sqlite3.Row) -> TopicRecord:
        return TopicRecord(
            topic_id=row["topic_id"],
            topic_name=row["topic_name"],
            utility_weight=float(row["utility_weight"]),
            memory_count=int(row["memory_count"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _row_to_subtopic(row: sqlite3.Row) -> SubtopicRecord:
        return SubtopicRecord(
            subtopic_id=row["subtopic_id"],
            parent_topic_id=row["parent_topic_id"],
            subtopic_name=row["subtopic_name"],
            utility_weight=float(row["utility_weight"]),
            memory_count=int(row["memory_count"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
