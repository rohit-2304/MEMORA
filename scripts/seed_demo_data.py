"""Seed synthetic demo data and run an end-to-end milestone verification walk-through."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.models.memory import CandidateMemory, MemoryType
from app.services.memory_engine import MemoryEngine


DEMO_MEMORIES = [
    CandidateMemory(
        content="User is a third-year IT engineering student.",
        memory_type=MemoryType.FACT,
        topic="Education",
        subtopic="Academic Background",
        confidence=0.95,
        provenance="demo_seed_01",
    ),
    CandidateMemory(
        content="User completed coursework in operating systems, DBMS, and computer networks.",
        memory_type=MemoryType.EVENT,
        topic="Education",
        subtopic="Coursework & Research",
        confidence=0.90,
        provenance="demo_seed_01",
    ),
    CandidateMemory(
        content="User is interested in machine learning systems and efficient inference.",
        memory_type=MemoryType.PREFERENCE,
        topic="Career",
        subtopic="Technical Interests",
        confidence=0.94,
        provenance="demo_seed_02",
    ),
    CandidateMemory(
        content="User is interested in scalable backend engineering and distributed APIs.",
        memory_type=MemoryType.PREFERENCE,
        topic="Career",
        subtopic="Technical Interests",
        confidence=0.91,
        provenance="demo_seed_02",
    ),
    CandidateMemory(
        content="User plans to target ML systems engineering internships next semester.",
        memory_type=MemoryType.GOAL,
        topic="Career",
        subtopic="Career Goals",
        confidence=0.92,
        provenance="demo_seed_02",
    ),
    CandidateMemory(
        content="User prefers Python for machine learning and rapid backend prototyping.",
        memory_type=MemoryType.PREFERENCE,
        topic="Technical Skills",
        subtopic="Programming Languages",
        confidence=0.96,
        provenance="demo_seed_03",
    ),
    CandidateMemory(
        content="User is familiar with C# and .NET from college lab assignments.",
        memory_type=MemoryType.SKILL,
        topic="Technical Skills",
        subtopic="Programming Languages",
        confidence=0.88,
        provenance="demo_seed_03",
    ),
    CandidateMemory(
        content="User builds REST APIs with FastAPI and Pydantic.",
        memory_type=MemoryType.SKILL,
        topic="Technical Skills",
        subtopic="AI & ML Frameworks",
        confidence=0.93,
        provenance="demo_seed_03",
    ),
    CandidateMemory(
        content="User uses Python Flask for small internal web utilities.",
        memory_type=MemoryType.SKILL,
        topic="Technical Skills",
        subtopic="Tools & Platforms",
        confidence=0.87,
        provenance="demo_seed_03",
    ),
    CandidateMemory(
        content="User decided to use ChromaDB for persistent local vector storage.",
        memory_type=MemoryType.DECISION,
        topic="Projects",
        subtopic="Project Work",
        confidence=0.95,
        provenance="demo_seed_04",
    ),
    CandidateMemory(
        content="User is developing a Specialist-Model Memory Layer for their BE final year project.",
        memory_type=MemoryType.GOAL,
        topic="Projects",
        subtopic="Project Work",
        confidence=0.96,
        provenance="demo_seed_04",
    ),
    CandidateMemory(
        content="User prefers concise, structured technical explanations with runnable code.",
        memory_type=MemoryType.PREFERENCE,
        topic="Preferences",
        subtopic="Workflow & Communication",
        confidence=0.90,
        provenance="demo_seed_05",
    ),
]


def main() -> None:
    settings = get_settings()
    engine = MemoryEngine(settings)
    try:
        existing = engine.list_memories()
        if existing:
            print(f"Database already has {len(existing)} memory record(s). Skipping duplicate seed.")
        else:
            records, insert_ms = engine.insert_direct(DEMO_MEMORIES)
            print(f"Seeded {len(records)} demo memories in {insert_ms:.2f} ms.")

        hierarchy = engine.get_hierarchy()
        print(
            f"\nHierarchy summary: {hierarchy.total_topics} topics, "
            f"{hierarchy.total_subtopics} subtopics"
        )
        for node in hierarchy.hierarchy:
            print(f"  - {node.topic.topic_name} (utility={node.topic.utility_weight:.3f})")
            for sub in node.subtopics:
                print(
                    f"      └─ {sub.subtopic_name} "
                    f"(utility={sub.utility_weight:.3f}, count={sub.memory_count})"
                )

        query = "What are the user's technical interests and Python tools?"
        search_out = engine.search_memories(query=query, top_k=5, alpha=0.8, beta=0.2)
        print(f"\nSample Query: '{query}' (latency={search_out.retrieval_latency_ms:.2f} ms)")
        for idx, item in enumerate(search_out.results, start=1):
            print(
                f"  {idx}. [{item.topic_name} > {item.subtopic_name}] "
                f"sim={item.semantic_similarity:.4f} util={item.utility_weight:.4f} "
                f"score={item.final_score:.4f} | {item.content}"
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
