"""Tests for Modules 2 & 3: Low-Cost Insertion and Hierarchical Storage."""

from app.models.memory import CandidateMemory, MemoryStatus, MemoryType


def test_insert_single_memory_persists_as_pending(memory_engine):
    candidate = CandidateMemory(
        content="User is pursuing a BE in Information Technology.",
        memory_type=MemoryType.FACT,
        topic="Education",
        subtopic="Academic Background",
        confidence=0.92,
        provenance="test_insert_01",
    )
    records, latency_ms = memory_engine.insert_direct([candidate])

    assert len(records) == 1
    assert latency_ms >= 0.0

    rec = records[0]
    assert rec.status == MemoryStatus.PENDING
    assert rec.utility_weight == 0.5
    assert rec.topic_name == "Education"
    assert rec.subtopic_name == "Academic Background"

    fetched = memory_engine.get_memory(rec.memory_id)
    assert fetched is not None
    assert fetched.content == candidate.content
    assert fetched.embedding is not None
    assert len(fetched.embedding) == 384
    assert fetched.status == MemoryStatus.PENDING


def test_multiple_memories_stored_under_distinct_topics(memory_engine):
    candidates = [
        CandidateMemory(
            content="User studies computer networks and distributed systems.",
            memory_type=MemoryType.FACT,
            topic="Education",
            subtopic="Coursework",
            provenance="seed",
        ),
        CandidateMemory(
            content="User wants to work as an ML systems engineer.",
            memory_type=MemoryType.GOAL,
            topic="Career",
            subtopic="Career Goals",
            provenance="seed",
        ),
        CandidateMemory(
            content="User has experience with Docker and Linux containers.",
            memory_type=MemoryType.SKILL,
            topic="Technical Skills",
            subtopic="Tools & Platforms",
            provenance="seed",
        ),
        CandidateMemory(
            content="User prefers concise code reviews with clear examples.",
            memory_type=MemoryType.PREFERENCE,
            topic="Preferences",
            subtopic="Workflow",
            provenance="seed",
        ),
    ]

    records, _ = memory_engine.insert_direct(candidates)
    assert len(records) == 4

    hierarchy = memory_engine.get_hierarchy()
    assert hierarchy.total_topics == 4
    assert hierarchy.total_subtopics == 4

    edu_memories = memory_engine.list_memories(topic="Education")
    assert len(edu_memories) == 1
    assert edu_memories[0].content == "User studies computer networks and distributed systems."

    pending_report = memory_engine.inspect_consolidation()
    assert pending_report.implemented is False
    assert pending_report.pending_count == 4
    assert pending_report.pending_by_topic["Career"] == 1
