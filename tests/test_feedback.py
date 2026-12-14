"""Tests for Module 5: Retrieval Usefulness Feedback and Ranking Effects."""

from app.models.memory import CandidateMemory, MemoryType


def test_feedback_updates_and_bounds_weights(memory_engine):
    candidates = [
        CandidateMemory(
            content="User prefers Python for machine learning development.",
            memory_type=MemoryType.PREFERENCE,
            topic="Technical Skills",
            subtopic="Programming Languages",
            provenance="fb_test",
        ),
        CandidateMemory(
            content="User prefers PyTorch for neural network experiments.",
            memory_type=MemoryType.PREFERENCE,
            topic="Technical Skills",
            subtopic="AI Frameworks",
            provenance="fb_test",
        ),
    ]
    records, _ = memory_engine.insert_direct(candidates)
    mem_a, mem_b = records[0], records[1]

    # Repeated positive feedback saturates safely at 1.0
    last_fb = None
    for _ in range(10):
        last_fb = memory_engine.submit_feedback(mem_a.memory_id, useful=True)
    assert last_fb is not None
    assert last_fb.new_utility_weight == 1.0
    assert 0.0 <= last_fb.subtopic_utility_weight <= 1.0
    assert 0.0 <= last_fb.topic_utility_weight <= 1.0

    # Repeated unhelpful feedback never increases weight and floors at 0.0
    prev_weight = mem_b.utility_weight
    for _ in range(15):
        fb_neg = memory_engine.submit_feedback(mem_b.memory_id, useful=False)
        assert fb_neg is not None
        assert fb_neg.new_utility_weight <= prev_weight
        assert 0.0 <= fb_neg.new_utility_weight <= 1.0
        prev_weight = fb_neg.new_utility_weight
    assert prev_weight == 0.0


def test_feedback_changes_ranking_for_comparable_memories(memory_engine):
    # Two semantically comparable memories on backend/web frameworks
    candidates = [
        CandidateMemory(
            content="User uses Python FastAPI for building backend web services.",
            memory_type=MemoryType.SKILL,
            topic="Technical Skills",
            subtopic="Backend Frameworks",
            provenance="rank_shift",
        ),
        CandidateMemory(
            content="User uses Python Django for building backend web services.",
            memory_type=MemoryType.SKILL,
            topic="Technical Skills",
            subtopic="Backend Frameworks",
            provenance="rank_shift",
        ),
    ]
    records, _ = memory_engine.insert_direct(candidates)
    query = "Which Python framework does the user use for backend web services?"

    before = memory_engine.search_memories(query=query, top_k=2, alpha=0.7, beta=0.3)
    assert len(before.results) == 2

    # Identify the 2nd-ranked memory and reinforce it with useful feedback while marking 1st unhelpful
    first_id = before.results[0].memory_id
    second_id = before.results[1].memory_id

    for _ in range(4):
        memory_engine.submit_feedback(second_id, useful=True, query=query)
    for _ in range(3):
        memory_engine.submit_feedback(first_id, useful=False, query=query)

    after = memory_engine.search_memories(query=query, top_k=2, alpha=0.7, beta=0.3)
    assert after.results[0].memory_id == second_id
    assert after.results[0].utility_weight > after.results[1].utility_weight
