"""Tests for Module 4: Semantic Retrieval, Pending Searchability, and Weighted Ranking."""

from app.models.memory import CandidateMemory, MemoryStatus, MemoryType

SYNTHETIC_DATASET = [
    ("User is a third-year IT engineering student.", MemoryType.FACT, "Education", "Academic Background"),
    ("User has a strong GPA in algorithms and databases.", MemoryType.FACT, "Education", "Academic Background"),
    ("User completed an operating systems lab project in C.", MemoryType.EVENT, "Education", "Coursework"),
    ("User is interested in machine learning systems research.", MemoryType.PREFERENCE, "Career", "Technical Interests"),
    ("User is interested in distributed backend engineering.", MemoryType.PREFERENCE, "Career", "Technical Interests"),
    ("User aims to join an AI infrastructure team after graduation.", MemoryType.GOAL, "Career", "Career Goals"),
    ("User prefers Python for machine learning projects.", MemoryType.PREFERENCE, "Technical Skills", "Programming Languages"),
    ("User is proficient in FastAPI and REST API design.", MemoryType.SKILL, "Technical Skills", "AI & ML Frameworks"),
    ("User is familiar with C# and .NET basics.", MemoryType.SKILL, "Technical Skills", "Programming Languages"),
    ("User uses Docker and Git in daily development.", MemoryType.SKILL, "Technical Skills", "Tools & Platforms"),
    ("User decided to use ChromaDB for local vector storage.", MemoryType.DECISION, "Projects", "Project Work"),
    ("User is building an LLM memory middleware for their BE final year project.", MemoryType.GOAL, "Projects", "Project Work"),
]


def _seed_synthetic(memory_engine) -> dict[str, str]:
    candidates = [
        CandidateMemory(
            content=content,
            memory_type=mtype,
            topic=topic,
            subtopic=subtopic,
            confidence=0.9,
            provenance="synthetic_eval",
        )
        for content, mtype, topic, subtopic in SYNTHETIC_DATASET
    ]
    records, _ = memory_engine.insert_direct(candidates)
    return {rec.content: rec.memory_id for rec in records}


def test_semantic_retrieval_synthetic_dataset_and_pending_visibility(memory_engine):
    id_by_content = _seed_synthetic(memory_engine)

    eval_cases = [
        (
            "What programming language does the user prefer for ML?",
            {"User prefers Python for machine learning projects."},
        ),
        (
            "What is the user studying in university?",
            {"User is a third-year IT engineering student."},
        ),
        (
            "Which vector database did the user choose for their project?",
            {"User decided to use ChromaDB for local vector storage."},
        ),
        (
            "What are the user's career interests in engineering?",
            {
                "User is interested in machine learning systems research.",
                "User is interested in distributed backend engineering.",
            },
        ),
    ]

    for query, expected_contents in eval_cases:
        out = memory_engine.search_memories(query=query, top_k=5, alpha=0.8, beta=0.2)
        assert out.total_results > 0
        assert out.retrieval_latency_ms >= 0.0
        # Newly inserted pending memories must be immediately searchable
        assert all(item.status == MemoryStatus.PENDING for item in out.results)

        top_contents = {item.content for item in out.results[:3]}
        assert top_contents & expected_contents, (
            f"Expected one of {expected_contents} in top 3 for query '{query}', got {top_contents}"
        )

        # Verify score ranges and formula consistency
        for item in out.results:
            assert 0.0 <= item.semantic_similarity <= 1.0
            assert 0.0 <= item.utility_weight <= 1.0
            assert 0.0 <= item.final_score <= 1.0
            expected_score = round(0.8 * item.semantic_similarity + 0.2 * item.normalized_utility, 4)
            assert abs(item.final_score - expected_score) <= 1e-3


def test_relevance_dominance_and_topic_filter(memory_engine):
    id_by_content = _seed_synthetic(memory_engine)
    # Boost an unrelated Education memory to maximum utility=1.0
    edu_id = id_by_content["User has a strong GPA in algorithms and databases."]
    for _ in range(6):
        memory_engine.submit_feedback(edu_id, useful=True)

    # Query specifically about ChromaDB vector storage: strong semantic relevance must still win
    out = memory_engine.search_memories(
        query="Which vector database did the user choose?",
        top_k=5,
        alpha=0.8,
        beta=0.2,
    )
    assert out.results[0].content == "User decided to use ChromaDB for local vector storage."

    # Relevance-only baseline (beta=0.0) should rank strictly by semantic similarity
    baseline = memory_engine.search_memories(
        query="What programming language does the user prefer?",
        top_k=5,
        alpha=1.0,
        beta=0.0,
    )
    sims = [item.semantic_similarity for item in baseline.results]
    assert sims == sorted(sims, reverse=True)

    # Explicit topic filter returns only memories under that topic
    filtered = memory_engine.search_memories(
        query="engineering and databases",
        top_k=5,
        topic="Education",
    )
    assert filtered.total_results > 0
    assert all(item.topic_name == "Education" for item in filtered.results)
