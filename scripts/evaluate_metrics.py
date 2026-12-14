"""Evaluate MEMORA 20% milestone metrics on a realistic multi-topic benchmark and generate charts + PDF report."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.models.memory import CandidateMemory, MemoryType
from app.modules.extraction import ConversationInput
from app.services.memory_engine import MemoryEngine


# --- Realistic Evaluation Datasets (Explicit, Implicit, Noisy, Competing) ---

EXTRACTION_CASES = [
    (
        "I am a third-year IT engineering student. I live in Pune.",
        [("student", MemoryType.FACT), ("Pune", MemoryType.FACT)],
    ),
    (
        "I prefer Python for machine learning projects. I like concise explanations.",
        [("Python", MemoryType.PREFERENCE), ("concise", MemoryType.PREFERENCE)],
    ),
    (
        "I decided to use ChromaDB for local vector storage.",
        [("ChromaDB", MemoryType.DECISION)],
    ),
    (
        "I completed a hackathon project on distributed APIs last week.",
        [("hackathon", MemoryType.EVENT)],
    ),
    (
        "My goal is to get an ML systems engineering internship next semester.",
        [("internship", MemoryType.GOAL)],
    ),
    (
        "I am proficient in FastAPI and Docker for backend services.",
        [("FastAPI", MemoryType.SKILL)],
    ),
    # Harder / implicit / mixed-turn cases
    (
        "Switching our vector store from FAISS to ChromaDB saved a lot of setup.",
        [("ChromaDB", MemoryType.DECISION)],
    ),
    (
        "Hey, quick question—I'm working on my BE thesis in NLP, can you explain attention?",
        [("thesis", MemoryType.FACT)],
    ),
    (
        "FastAPI and PostgreSQL have been our main backend stack for six months.",
        [("FastAPI", MemoryType.SKILL)],
    ),
    (
        "Yesterday I presented our architecture diagram to the review panel.",
        [("architecture", MemoryType.EVENT)],
    ),
    (
        "Honestly, I hate verbose boilerplate code when prototyping.",
        [("boilerplate", MemoryType.PREFERENCE)],
    ),
    (
        "We're aiming to benchmark latency under 100ms on CPU before final submission.",
        [("100ms", MemoryType.GOAL)],
    ),
    # Non-memory filler / pure questions (should extract 0)
    ("Hello! Thanks, okay.", []),
    ("What is the weather today?", []),
    ("Can you summarize that again?", []),
]

CORPUS_MEMORIES = [
    # Education (with overlapping academic distractors)
    ("User is a third-year IT engineering student.", MemoryType.FACT, "Education", "Academic Background"),
    ("User has a 9.1 CGPA in algorithms and database systems.", MemoryType.FACT, "Education", "Academic Background"),
    ("User completed an operating systems lab project in C.", MemoryType.EVENT, "Education", "Coursework"),
    ("User completed coursework in computer networks and DBMS.", MemoryType.EVENT, "Education", "Coursework"),
    ("User studied linear algebra and probability in second year.", MemoryType.EVENT, "Education", "Coursework"),
    ("User wrote a mini-project on B-tree indexing for DBMS lab.", MemoryType.EVENT, "Education", "Coursework"),
    ("User is taking an elective on cloud computing this semester.", MemoryType.FACT, "Education", "Coursework"),
    # Career & Interests
    ("User is interested in machine learning systems research.", MemoryType.PREFERENCE, "Career", "Technical Interests"),
    ("User is interested in scalable backend engineering and distributed APIs.", MemoryType.PREFERENCE, "Career", "Technical Interests"),
    ("User reads papers on efficient transformer inference.", MemoryType.PREFERENCE, "Career", "Technical Interests"),
    ("User follows engineering blogs on distributed consensus and caching.", MemoryType.PREFERENCE, "Career", "Technical Interests"),
    ("User plans to target ML systems engineering internships next semester.", MemoryType.GOAL, "Career", "Career Goals"),
    ("User aims to join an AI infrastructure team after graduation.", MemoryType.GOAL, "Career", "Career Goals"),
    ("User wants to publish a workshop paper on agent memory.", MemoryType.GOAL, "Career", "Career Goals"),
    # Technical Skills (with competing frameworks/tools/DBs for feedback testing)
    ("User prefers Python for machine learning and rapid prototyping.", MemoryType.PREFERENCE, "Technical Skills", "Programming Languages"),
    ("User is familiar with C# and .NET from college assignments.", MemoryType.SKILL, "Technical Skills", "Programming Languages"),
    ("User uses TypeScript for frontend dashboard scripting.", MemoryType.SKILL, "Technical Skills", "Programming Languages"),
    ("User knows Java from object-oriented programming coursework.", MemoryType.SKILL, "Technical Skills", "Programming Languages"),
    ("User knows SQL for analytical queries and schema design.", MemoryType.SKILL, "Technical Skills", "Programming Languages"),
    ("User builds production REST APIs with FastAPI and Pydantic.", MemoryType.SKILL, "Technical Skills", "AI & ML Frameworks"),
    ("User used Django for an older college web portal.", MemoryType.SKILL, "Technical Skills", "AI & ML Frameworks"),
    ("User uses Python Flask for small internal web utilities.", MemoryType.SKILL, "Technical Skills", "Tools & Platforms"),
    ("User uses PyTorch and HuggingFace Transformers on CPU.", MemoryType.SKILL, "Technical Skills", "AI & ML Frameworks"),
    ("User experimented with TensorFlow 2.16 for image classification.", MemoryType.SKILL, "Technical Skills", "AI & ML Frameworks"),
    ("User uses Docker and Git in daily backend development.", MemoryType.SKILL, "Technical Skills", "Tools & Platforms"),
    ("User prefers PostgreSQL for relational production workloads.", MemoryType.PREFERENCE, "Technical Skills", "Tools & Platforms"),
    ("User used MySQL during sophomore database lab sessions.", MemoryType.SKILL, "Technical Skills", "Tools & Platforms"),
    ("User uses Redis occasionally for lightweight response caching.", MemoryType.SKILL, "Technical Skills", "Tools & Platforms"),
    # Projects (overlapping keywords: memory, vector, database, Python, API)
    ("User decided to use ChromaDB for persistent local vector storage.", MemoryType.DECISION, "Projects", "Project Work"),
    ("User previously tested FAISS before switching to ChromaDB.", MemoryType.EVENT, "Projects", "Project Work"),
    ("User is developing MEMORA, a Specialist-Model Memory Layer for their BE project.", MemoryType.GOAL, "Projects", "Project Work"),
    ("User decided to use SQLite for persisting the Topic-Subtopic hierarchy.", MemoryType.DECISION, "Projects", "Project Work"),
    ("User built a vanilla HTML/JS chat inspector UI served by FastAPI.", MemoryType.EVENT, "Projects", "Project Work"),
    ("User integrated Groq Qwen for the live demo chat endpoint.", MemoryType.EVENT, "Projects", "Project Work"),
    ("User designed a 5-module pipeline for extraction, insertion, storage, retrieval, and feedback.", MemoryType.FACT, "Projects", "Project Work"),
    # Preferences & Workflow
    ("User prefers concise, structured technical explanations with runnable code.", MemoryType.PREFERENCE, "Preferences", "Workflow & Communication"),
    ("User prefers dark mode in code editors and web dashboards.", MemoryType.PREFERENCE, "Preferences", "Workflow & Communication"),
    ("User dislikes verbose boilerplate and unnecessary wrapper abstractions.", MemoryType.PREFERENCE, "Preferences", "Workflow & Communication"),
    ("User prefers running CPU-only models locally for reproducibility.", MemoryType.PREFERENCE, "Preferences", "Workflow & Communication"),
    ("User prefers keyboard shortcuts over mouse navigation in IDEs.", MemoryType.PREFERENCE, "Preferences", "Workflow & Communication"),
    # Personal & Milestones
    ("User lives in Pune and commutes to college.", MemoryType.FACT, "Personal", "General Background"),
    ("User presented the 20 percent milestone review in December.", MemoryType.EVENT, "Personal", "Events & Milestones"),
    ("User won second place in the college AI hackathon.", MemoryType.EVENT, "Personal", "Events & Milestones"),
    ("User attended a workshop on retrieval-augmented generation.", MemoryType.EVENT, "Personal", "Events & Milestones"),
    ("User scheduled weekly team syncs every Sunday evening.", MemoryType.EVENT, "Personal", "Events & Milestones"),
    # Intentional near-duplicates to measure duplicate rate pre-consolidation
    ("User prefers Python for machine learning projects.", MemoryType.PREFERENCE, "Technical Skills", "Programming Languages"),
    ("User builds REST APIs using FastAPI and Pydantic.", MemoryType.SKILL, "Technical Skills", "AI & ML Frameworks"),
    ("User decided on ChromaDB for local vector persistence.", MemoryType.DECISION, "Projects", "Project Work"),
]

# Mix of direct, paraphrased, and competing-memory queries
RETRIEVAL_QUERIES = [
    (
        "What programming language does the user prefer for ML?",
        {"User prefers Python for machine learning and rapid prototyping.", "User prefers Python for machine learning projects."},
    ),
    (
        "What degree and year is the user currently in?",
        {"User is a third-year IT engineering student."},
    ),
    (
        "Which vector store did the user choose over FAISS?",
        {"User decided to use ChromaDB for persistent local vector storage.", "User decided on ChromaDB for local vector persistence."},
    ),
    (
        "Where is the topic and subtopic tree persisted?",
        {"User decided to use SQLite for persisting the Topic-Subtopic hierarchy."},
    ),
    (
        "What kind of role is the user targeting after college?",
        {"User aims to join an AI infrastructure team after graduation.", "User plans to target ML systems engineering internships next semester."},
    ),
    (
        "Which Python web framework should I recommend for their new API?",
        {"User builds production REST APIs with FastAPI and Pydantic.", "User builds REST APIs using FastAPI and Pydantic."},
    ),
    (
        "Which relational database does the user prefer for real workloads?",
        {"User prefers PostgreSQL for relational production workloads."},
    ),
    (
        "What DevOps and version control tools are in their daily workflow?",
        {"User uses Docker and Git in daily backend development."},
    ),
    (
        "What is the name and goal of their BE final year project?",
        {"User is developing MEMORA, a Specialist-Model Memory Layer for their BE project."},
    ),
    (
        "How should the assistant format technical answers?",
        {"User prefers concise, structured technical explanations with runnable code."},
    ),
    (
        "What competition achievement does the user have?",
        {"User won second place in the college AI hackathon."},
    ),
    (
        "Where is the user based geographically?",
        {"User lives in Pune and commutes to college."},
    ),
    (
        "Why does the user avoid GPU-only dependencies in this prototype?",
        {"User prefers running CPU-only models locally for reproducibility."},
    ),
    (
        "Which LLM provider is wired into the demo chat proxy?",
        {"User integrated Groq Qwen for the live demo chat endpoint."},
    ),
    (
        "What UI theme does the user like?",
        {"User prefers dark mode in code editors and web dashboards."},
    ),
]


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def compute_ndcg(relevances: list[int], k: int) -> float:
    rel_k = relevances[:k]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel_k))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def eval_retrieval_mode(
    engine: MemoryEngine,
    use_topic_routing: bool,
    alpha: float = 0.8,
    beta: float = 0.2,
) -> dict:
    r1_hits, r3_hits, r5_hits = [], [], []
    mrrs, ndcg5s, latencies, ctx_tokens = [], [], [], []

    for query, expected_set in RETRIEVAL_QUERIES:
        out = engine.search_memories(
            query=query,
            top_k=5,
            alpha=alpha,
            beta=beta,
            use_topic_routing=use_topic_routing,
        )
        latencies.append(out.retrieval_latency_ms)
        ctx_tokens.append(round(len(out.memory_context.split()) * 1.33))

        contents = [item.content for item in out.results]
        rels = [1 if c in expected_set else 0 for c in contents]

        r1_hits.append(1.0 if any(rels[:1]) else 0.0)
        r3_hits.append(1.0 if any(rels[:3]) else 0.0)
        r5_hits.append(1.0 if any(rels[:5]) else 0.0)

        rr = 0.0
        for idx, r in enumerate(rels, start=1):
            if r == 1:
                rr = 1.0 / idx
                break
        mrrs.append(rr)
        ndcg5s.append(compute_ndcg(rels, 5))

    return {
        "recall_at_1": round(float(np.mean(r1_hits)), 4),
        "recall_at_3": round(float(np.mean(r3_hits)), 4),
        "recall_at_5": round(float(np.mean(r5_hits)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "ndcg_at_5": round(float(np.mean(ndcg5s)), 4),
        "median_latency_ms": round(float(np.median(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_context_tokens": round(float(np.mean(ctx_tokens)), 1),
    }


def main() -> None:
    artifacts_dir = ROOT / "eval_artifacts"
    if artifacts_dir.exists():
        shutil.rmtree(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = ROOT / "evaluation_report.pdf"
    if pdf_path.exists():
        pdf_path.unlink()

    tmp_dir = Path(tempfile.mkdtemp(prefix="memora_eval_"))
    try:
        settings = Settings(
            chroma_persist_dir=str(tmp_dir / "chroma_db"),
            hierarchy_db_path=str(tmp_dir / "hierarchy.db"),
            extraction_mode="semantic_lightweight",
            llm_api_key="",
            groq_api_key="",
        )
        engine = MemoryEngine(settings)
        _ = engine.embedding_service.embed_text("warmup")

        # 1. Module 1: Extraction Evaluation (strict: keyword AND MemoryType must match)
        ext_latencies = []
        tp = fp = fn = 0
        valid_count = 0
        total_extracted = 0

        for idx, (text, expected_pairs) in enumerate(EXTRACTION_CASES):
            t0 = time.perf_counter()
            res = engine.extractor.extract_with_meta(
                ConversationInput(user_message=text, conversation_id=f"eval_ext_{idx}")
            )
            ext_latencies.append((time.perf_counter() - t0) * 1000.0)

            candidates = res.candidates
            total_extracted += len(candidates)
            valid_count += sum(1 for c in candidates if isinstance(c, CandidateMemory) and c.content)

            matched_expected = set()
            for cand in candidates:
                hit = False
                for e_idx, (kw, etype) in enumerate(expected_pairs):
                    if (
                        e_idx not in matched_expected
                        and kw.lower() in cand.content.lower()
                        and cand.memory_type == etype
                    ):
                        matched_expected.add(e_idx)
                        hit = True
                        break
                if hit:
                    tp += 1
                else:
                    fp += 1
            fn += len(expected_pairs) - len(matched_expected)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        extraction_metrics = {
            "cases": len(EXTRACTION_CASES),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "structured_validity_rate": round(valid_count / total_extracted if total_extracted else 1.0, 4),
            "median_latency_ms": round(float(np.median(ext_latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(ext_latencies, 95)), 2),
        }

        # 2. Modules 2-3: Insertion & Storage Evaluation
        insert_latencies = []
        inserted_by_content = {}
        raw_text_bytes = sum(len(c.encode("utf-8")) for c, _, _, _ in CORPUS_MEMORIES)

        t_bulk_start = time.perf_counter()
        for idx, (content, mtype, topic, subtopic) in enumerate(CORPUS_MEMORIES):
            cand = CandidateMemory(
                content=content,
                memory_type=mtype,
                topic=topic,
                subtopic=subtopic,
                confidence=0.92,
                provenance=f"eval_seed_{idx:02d}",
            )
            recs, lat_ms = engine.insert_direct([cand])
            insert_latencies.append(lat_ms)
            inserted_by_content[content] = recs[0].memory_id
        total_insert_sec = time.perf_counter() - t_bulk_start

        chroma_bytes = dir_size_bytes(Path(settings.chroma_persist_dir))
        sqlite_bytes = dir_size_bytes(Path(settings.hierarchy_db_path))
        total_storage_bytes = chroma_bytes + sqlite_bytes

        all_recs = [engine.get_memory(mid) for mid in inserted_by_content.values()]
        embs = np.asarray([r.embedding for r in all_recs if r and r.embedding], dtype=np.float32)
        sim_mat = embs @ embs.T
        dup_count = 0
        for i in range(len(embs)):
            for j in range(i + 1, len(embs)):
                if sim_mat[i, j] >= 0.88:
                    dup_count += 1

        hierarchy = engine.get_hierarchy()
        sqlite_count = sum(node.topic.memory_count for node in hierarchy.hierarchy)
        chroma_count = engine.storage.count_memories()

        storage_metrics = {
            "total_memories": chroma_count,
            "avg_insertion_latency_ms": round(float(np.mean(insert_latencies)), 2),
            "median_insertion_latency_ms": round(float(np.median(insert_latencies)), 2),
            "p95_insertion_latency_ms": round(float(np.percentile(insert_latencies, 95)), 2),
            "write_throughput_mem_per_sec": round(len(CORPUS_MEMORIES) / total_insert_sec, 2),
            "raw_text_kb": round(raw_text_bytes / 1024.0, 2),
            "storage_total_kb": round(total_storage_bytes / 1024.0, 2),
            "storage_overhead_ratio": round(total_storage_bytes / max(raw_text_bytes, 1), 2),
            "duplicate_pair_rate": round(dup_count / max(len(CORPUS_MEMORIES), 1), 4),
            "hierarchy_consistent": sqlite_count == chroma_count,
            "total_topics": hierarchy.total_topics,
            "total_subtopics": hierarchy.total_subtopics,
        }

        # 3. Module 4: Flat vs Hierarchical Retrieval
        flat_metrics = eval_retrieval_mode(engine, use_topic_routing=False, alpha=0.8, beta=0.2)
        hier_metrics = eval_retrieval_mode(engine, use_topic_routing=True, alpha=0.8, beta=0.2)

        # 4. Module 5: Relevance-Only vs Relevance + Usefulness Feedback
        # Measure before feedback (beta=0.0) vs after feedback (beta=0.2) on competing memories
        rel_only = eval_retrieval_mode(engine, use_topic_routing=True, alpha=1.0, beta=0.0)

        fastapi_id = inserted_by_content["User builds production REST APIs with FastAPI and Pydantic."]
        django_id = inserted_by_content["User used Django for an older college web portal."]
        flask_id = inserted_by_content["User uses Python Flask for small internal web utilities."]
        pg_id = inserted_by_content["User prefers PostgreSQL for relational production workloads."]
        mysql_id = inserted_by_content["User used MySQL during sophomore database lab sessions."]

        for _ in range(4):
            engine.submit_feedback(fastapi_id, useful=True, query="Which Python web framework?")
            engine.submit_feedback(pg_id, useful=True, query="Which relational database?")
        for _ in range(3):
            engine.submit_feedback(django_id, useful=False, query="Which Python web framework?")
            engine.submit_feedback(flask_id, useful=False, query="Which Python web framework?")
            engine.submit_feedback(mysql_id, useful=False, query="Which relational database?")

        rel_plus_util = eval_retrieval_mode(engine, use_topic_routing=True, alpha=0.8, beta=0.2)

        feedback_metrics = {
            "relevance_only": rel_only,
            "relevance_plus_utility": rel_plus_util,
            "reinforced_fastapi_utility": engine.get_memory(fastapi_id).utility_weight,
            "decayed_flask_utility": engine.get_memory(flask_id).utility_weight,
            "reinforced_postgres_utility": engine.get_memory(pg_id).utility_weight,
            "decayed_mysql_utility": engine.get_memory(mysql_id).utility_weight,
        }

        results = {
            "module_1_extraction": extraction_metrics,
            "modules_2_3_insertion_storage": storage_metrics,
            "module_4_flat_vs_hierarchical": {
                "flat": flat_metrics,
                "hierarchical": hier_metrics,
            },
            "module_5_feedback_ranking": feedback_metrics,
        }
        (artifacts_dir / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

        # --- Charts ---
        w = 0.35

        # Chart 1: Flat vs Hierarchical Retrieval
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        metric_keys = ["recall_at_1", "recall_at_3", "recall_at_5", "mrr", "ndcg_at_5"]
        labels = ["Recall@1", "Recall@3", "Recall@5", "MRR", "nDCG@5"]
        x = np.arange(len(labels))
        b1 = ax.bar(x - w / 2, [flat_metrics[k] for k in metric_keys], w, label="Flat Vector", color="#64748b")
        b2 = ax.bar(x + w / 2, [hier_metrics[k] for k in metric_keys], w, label="Hierarchical (Routed)", color="#0284c7")
        ax.bar_label(b1, fmt="%.2f", padding=2, fontsize=8)
        ax.bar_label(b2, fmt="%.2f", padding=2, fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Score")
        ax.set_title(f"Retrieval Quality ({len(RETRIEVAL_QUERIES)} Queries, {len(CORPUS_MEMORIES)} Memories)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        chart1 = artifacts_dir / "retrieval_comparison.png"
        fig.savefig(chart1, dpi=160)
        plt.close(fig)

        # Chart 2: Median & P95 Latency
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        stages = ["Extraction", "Insertion", "Flat Retrieval", "Hier. Retrieval"]
        medians = [
            extraction_metrics["median_latency_ms"],
            storage_metrics["median_insertion_latency_ms"],
            flat_metrics["median_latency_ms"],
            hier_metrics["median_latency_ms"],
        ]
        p95s = [
            extraction_metrics["p95_latency_ms"],
            storage_metrics["p95_insertion_latency_ms"],
            flat_metrics["p95_latency_ms"],
            hier_metrics["p95_latency_ms"],
        ]
        x = np.arange(len(stages))
        b1 = ax.bar(x - w / 2, medians, w, label="Median (ms)", color="#22c55e")
        b2 = ax.bar(x + w / 2, p95s, w, label="p95 (ms)", color="#f59e0b")
        ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
        ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(stages)
        ax.set_ylabel("Latency (ms)")
        ax.set_title("CPU Latency Breakdown (all-MiniLM-L6-v2)")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        chart2 = artifacts_dir / "latency_breakdown.png"
        fig.savefig(chart2, dpi=160)
        plt.close(fig)

        # Chart 3: Relevance-Only vs Relevance + Utility
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        fb_labels = ["Recall@1", "Recall@3", "MRR", "nDCG@5"]
        fb_keys = ["recall_at_1", "recall_at_3", "mrr", "ndcg_at_5"]
        x = np.arange(len(fb_labels))
        b1 = ax.bar(x - w / 2, [rel_only[k] for k in fb_keys], w, label="Relevance-Only (b=0.0)", color="#94a3b8")
        b2 = ax.bar(x + w / 2, [rel_plus_util[k] for k in fb_keys], w, label="Relevance + Utility (b=0.2)", color="#2563eb")
        ax.bar_label(b1, fmt="%.2f", padding=2, fontsize=8)
        ax.bar_label(b2, fmt="%.2f", padding=2, fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(fb_labels)
        ax.set_ylabel("Score")
        ax.set_title("Ranking Comparison: Relevance-Only vs. Relevance + Usefulness")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        chart3 = artifacts_dir / "feedback_ranking.png"
        fig.savefig(chart3, dpi=160)
        plt.close(fig)

        # --- PDF Report ---
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=14)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "MEMORA - 20% Milestone Evaluation Report", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(
            0,
            6,
            f"CPU Baseline: all-MiniLM-L6-v2 | Corpus: {len(CORPUS_MEMORIES)} memories | Queries: {len(RETRIEVAL_QUERIES)}",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(3)

        def section(title: str, rows: list[tuple[str, str]]) -> None:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            for k, v in rows:
                pdf.cell(88, 6, f"  {k}:", border=0)
                pdf.cell(0, 6, str(v), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

        section(
            "1. Memory Extraction (Module 1 - Strict Keyword + Type Match)",
            [
                ("Eval Set (Explicit + Implicit + Filler)", f"{extraction_metrics['cases']} turns (TP={tp}, FP={fp}, FN={fn})"),
                ("Precision / Recall / F1", f"{extraction_metrics['precision']} / {extraction_metrics['recall']} / {extraction_metrics['f1_score']}"),
                ("Structured-Output Validity", f"{extraction_metrics['structured_validity_rate'] * 100:.1f}%"),
                ("Extraction Latency (Median / p95)", f"{extraction_metrics['median_latency_ms']} ms / {extraction_metrics['p95_latency_ms']} ms"),
            ],
        )

        section(
            "2. Insertion & Hierarchical Storage (Modules 2-3)",
            [
                ("Insertion Latency (Avg / Median / p95)", f"{storage_metrics['avg_insertion_latency_ms']} / {storage_metrics['median_insertion_latency_ms']} / {storage_metrics['p95_insertion_latency_ms']} ms"),
                ("Write Throughput", f"{storage_metrics['write_throughput_mem_per_sec']} memories/sec"),
                ("Storage Overhead (Chroma+SQLite / Raw)", f"{storage_metrics['storage_total_kb']} KB / {storage_metrics['raw_text_kb']} KB ({storage_metrics['storage_overhead_ratio']}x)"),
                ("Hierarchy Consistency", f"{storage_metrics['hierarchy_consistent']} ({storage_metrics['total_topics']} topics, {storage_metrics['total_subtopics']} subtopics)"),
                ("Duplicate Pair Rate (cos >= 0.88)", f"{storage_metrics['duplicate_pair_rate'] * 100:.1f}% (expected pre-consolidation)"),
            ],
        )

        section(
            "3. Retrieval: Flat Vector vs. Hierarchical Routing (Module 4)",
            [
                ("Flat (R@1 / R@3 / R@5 / MRR / nDCG@5)", f"{flat_metrics['recall_at_1']} / {flat_metrics['recall_at_3']} / {flat_metrics['recall_at_5']} / {flat_metrics['mrr']} / {flat_metrics['ndcg_at_5']}"),
                ("Hierarchical (R@1 / R@3 / R@5 / MRR / nDCG@5)", f"{hier_metrics['recall_at_1']} / {hier_metrics['recall_at_3']} / {hier_metrics['recall_at_5']} / {hier_metrics['mrr']} / {hier_metrics['ndcg_at_5']}"),
                ("Retrieval Latency (Flat vs Hier p95)", f"{flat_metrics['p95_latency_ms']} ms vs {hier_metrics['p95_latency_ms']} ms"),
                ("Avg Injected Context Tokens", f"~{hier_metrics['avg_context_tokens']} tokens (top_k=5)"),
            ],
        )

        section(
            "4. Usefulness Feedback & Consolidation Status (Module 5)",
            [
                ("Relevance-Only (R@1 / MRR / nDCG@5)", f"{rel_only['recall_at_1']} / {rel_only['mrr']} / {rel_only['ndcg_at_5']}"),
                ("Relevance + Utility (R@1 / MRR / nDCG@5)", f"{rel_plus_util['recall_at_1']} / {rel_plus_util['mrr']} / {rel_plus_util['ndcg_at_5']}"),
                ("Utility Shift (FastAPI / Flask)", f"0.5 -> {feedback_metrics['reinforced_fastapi_utility']} / 0.5 -> {feedback_metrics['decayed_flask_utility']}"),
                ("Pending (Post-20% Milestone)", "Duplicate/conflict resolution, merging, temporal decay, selective forgetting"),
            ],
        )

        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "Evaluation Charts", new_x="LMARGIN", new_y="NEXT")
        pdf.image(str(chart1), w=175)
        pdf.ln(3)
        pdf.image(str(chart2), w=175)
        pdf.add_page()
        pdf.image(str(chart3), w=175)

        pdf.output(str(pdf_path))
        print(json.dumps(results, indent=2))
        print(f"\nSaved PDF report to: {pdf_path}")
    finally:
        engine.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
