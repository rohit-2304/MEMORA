# MEMORA
### Memory Extraction, Management, Organization, Retention and Adaptation

> **A Specialist-Model Architecture for Adaptive Hierarchical Memory in LLM Agents** *(BE Final Year Project — 20% Milestone Prototype)*

**MEMORA** is an LLM-independent, CPU-compatible **memory middleware** built with **FastAPI**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **ChromaDB**, and **SQLite**. It extracts structured memories from conversations, stores them hierarchically (`Topic → Subtopic → Memory`), retrieves relevant context using weighted semantic + utility ranking, and adapts from retrieval usefulness feedback.

---

## Table of Contents

- [Why This Project?](#why-this-project)
- [System Architecture](#system-architecture)
- [Core Modules](#core-modules)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Steps to Run](#steps-to-run)
- [Demo Guide (Groq Qwen Chat UI & Swagger)](#demo-guide-groq-qwen-chat-ui--swagger)
- [API Endpoints](#api-endpoints)
- [Running Tests](#running-tests)
- [Milestone Status & Future Work](#milestone-status--future-work)

---

## Why This Project?

Standard LLM chat applications either stuff raw conversation history into the context window (high token cost, context rot) or rely on flat vector RAG (no memory lifecycle, no distinction between facts/preferences/goals, and no learning from whether a retrieved memory was actually useful).

This project introduces a **modular memory middleware** decoupled from the underlying chat LLM:

- **Provider-Independent**: Works with any LLM (demonstrated with **Groq Qwen** via `/ui`) or completely offline.
- **Hierarchical Organization**: Organizes memories into `Topic → Subtopic → Memory` with persistent utility weights at every level.
- **Low-Cost Append-First Ingestion**: Stores newly extracted memories immediately with `status="pending"` while keeping them instantly searchable.
- **Utility-Aware Retrieval**: Combines semantic similarity with learned usefulness weights so helpful memories surface reliably without overriding semantic relevance.

---

## System Architecture

### Logical Pipeline

```mermaid
flowchart TD
    A[External LLM App / Demo Chat UI / Swagger] --> B[FastAPI REST Layer]
    B --> C[MemoryEngine]

    C --> M1[Module 1: Lightweight Extraction<br/>MiniLM + Syntactic Cues / Optional LLM]
    M1 --> M2[Module 2: Low-Cost Insertion<br/>UUID, Timestamp, Pending Status]
    M2 --> M3[Module 3: Hierarchical Storage]

    C --> M4[Module 4: Retrieval & Weighted Ranking<br/>alpha * Sim + beta * Utility]
    C --> M5[Module 5: Usefulness Feedback<br/>Bounded 0..1 Updates]
    C --> M6[Module 5 Ext.: Consolidation Interface<br/>Pending Inspection Placeholder]

    M3 --> DB1[(ChromaDB<br/>Vectors + Memory Metadata)]
    M3 --> DB2[(SQLite<br/>Topics & Subtopics Hierarchy)]
```

### End-to-End Chat Demo Flow (`/ui` + Groq Qwen)

```text
User Prompt
   │
   ├──► 1. POST /v1/memories/search        ──► Retrieve top-K memories + compact memory_context
   │
   ├──► 2. POST /v1/demo/groq-chat         ──► Send prompt + memory_context to Groq (qwen/qwen3.8-27b)
   │
   ├──► 3. POST /v1/interactions           ──► Extract & insert new pending memories
   │
   └──► 4. POST /v1/memories/{id}/feedback ──► User marks memory Useful/Unhelpful → updates weights
```

---

## Core Modules

### Module 1 — Lightweight Memory Extraction (`app/modules/extraction.py`)
- Exposes a provider-independent `MemoryExtractor.extract(conversation)` interface.
- **`SemanticLightweightExtractor` (Default CPU Baseline)**: Splits utterances into atomic statements, classifies `MemoryType` (`FACT`, `PREFERENCE`, `DECISION`, `EVENT`, `GOAL`, `SKILL`) using syntactic cues + `all-MiniLM-L6-v2` prototype similarity, and maps each memory to a `Topic` and `Subtopic`.
- **`LLMJsonMemoryExtractor` (Optional)**: Supports any OpenAI-compatible `/chat/completions` endpoint (configured via `.env`), validates JSON with Pydantic, and automatically falls back to `SemanticLightweightExtractor` on missing credentials, network failures, or malformed output.
- *Note*: No specialist model has been fine-tuned yet in this 20% milestone; the interface is designed so a distilled specialist model can replace the baseline later.

### Module 2 — Low-Cost Memory Insertion (`app/modules/insertion.py`)
- Append-first single and batch insertion (`insert_one`, `insert_batch`).
- Generates `mem_<hex>` IDs, UTC timestamps, provenance (`source_id`), and 384-d embeddings (`all-MiniLM-L6-v2`) when not already provided.
- Marks records as `status="pending"` without blocking on deduplication or clustering, keeping them **immediately searchable**, and reports `insertion_latency_ms`.

### Module 3 — Persistent Hierarchical Storage (`app/modules/storage.py`)
- Maintains logical `TopicRecord → SubtopicRecord → MemoryRecord` relationships:
  - **ChromaDB** (`data/chroma_db/`, `hnsw:space="cosine"`): Stores vectors and flat memory metadata (`memory_type`, `topic_id`, `subtopic_id`, `topic_name`, `subtopic_name`, `utility_weight`, `confidence`, `status`, timestamps, `source_id`).
  - **SQLite** (`data/hierarchy.db`): Stores normalized `topics` and `subtopics` tables with persisted utility weights and memory counts, surviving server restarts.

### Module 4 — Hierarchical Retrieval & Weighted Ranking (`app/modules/retrieval.py`)
- Attempts lightweight topic routing first and automatically falls back to full-collection vector search if candidate coverage is low or similarity is weak.
- Ranks candidates using:
  $$\text{Retrieval Score} = \alpha \times \text{Semantic Similarity} + \beta \times \text{Normalized Utility Weight}$$
  - Defaults: `alpha = 0.8`, `beta = 0.2` (semantic relevance dominates).
  - Supports relevance-only baseline (`alpha = 1.0`, `beta = 0.0`), optional `topic`/`subtopic` filters, `top_k`, and compact LLM `memory_context` formatting.

### Module 5 — Retrieval Usefulness Feedback (`app/modules/feedback.py`)
- Updates utility weights strictly within `[0.0, 1.0]`:
  - Useful (`useful=true`): `min(1.0, old_weight + learning_rate)` (default `learning_rate = 0.1`)
  - Unhelpful (`useful=false`): `max(0.0, old_weight - unhelpful_decay_rate)` (default `unhelpful_decay_rate = 0.05`, never increases weight)
- Recomputes and persists aggregate utility weights for the parent `SubtopicRecord` and `TopicRecord`.

### Module 5 Extension — Consolidation Interface (`app/modules/consolidation.py`)
- Defines clean `ConsolidationInterface` hooks (`detect_duplicates`, `detect_conflicts`, `merge_memories`, `reorganize_hierarchy`, `normalize_or_decay_utilities`, `selective_forget`) for future milestones.
- `POST /v1/maintenance/consolidate` inspects and summarizes `pending` records awaiting maintenance.

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| Language | Python 3.12 (3.10+ compatible) |
| Web Framework | FastAPI + Uvicorn + Pydantic v2 |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (CPU, 384-d) |
| Vector Store | ChromaDB (`PersistentClient`, cosine space) |
| Hierarchy Store | SQLite (`sqlite3` stdlib) |
| Numerical Ops | NumPy |
| HTTP Client | HTTPX (optional Groq / OpenAI-compatible calls) |
| Testing | pytest |

---

## Project Structure

```text
implementation/
├── app/
│   ├── main.py                  # FastAPI app factory, lifespan, /ui & /docs routing
│   ├── config.py                # Environment-based Settings
│   ├── schemas.py               # Pydantic request & response schemas
│   ├── api/
│   │   └── routes.py            # /v1/*, /health, and /v1/demo/groq-chat endpoints
│   ├── models/
│   │   ├── memory.py            # MemoryType, MemoryStatus, CandidateMemory, MemoryRecord
│   │   ├── topic.py             # TopicRecord
│   │   └── subtopic.py          # SubtopicRecord
│   ├── modules/
│   │   ├── extraction.py        # Module 1: SemanticLightweightExtractor + LLM fallback
│   │   ├── insertion.py         # Module 2: Append-first insertion
│   │   ├── storage.py           # Module 3: ChromaDB + SQLite hierarchy store
│   │   ├── retrieval.py         # Module 4: Semantic retrieval & weighted ranking
│   │   ├── feedback.py          # Module 5: Bounded utility updates
│   │   └── consolidation.py     # Module 5 Ext.: Consolidation placeholder interface
│   ├── services/
│   │   ├── embedding_service.py # CPU SentenceTransformer wrapper
│   │   └── memory_engine.py     # Facade orchestrating Modules 1–5
│   └── static/
│       └── index.html           # Basic ChatGPT-like Demo UI (vanilla HTML/CSS/JS)
├── data/                        # Local persistent storage (gitignored)
│   ├── chroma_db/
│   └── hierarchy.db
├── scripts/
│   ├── seed_demo_data.py        # Synthetic 12-memory multi-topic seeder
│   └── sample_requests.sh       # End-to-end curl walkthrough script
├── tests/
│   ├── conftest.py
│   ├── test_extraction.py
│   ├── test_insertion.py
│   ├── test_retrieval.py
│   ├── test_feedback.py
│   └── test_end_to_end.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Steps to Run

### 1. Clone / Navigate to the Repository

```bash
cd /home/rohit/Rohit/Clg/BE-project/implementation
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **CPU-only tip (faster install without CUDA):**
> ```bash
> pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
> ```

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` to enable live **Groq Qwen** chat responses in `/ui` (optional—the core memory layer runs offline without any API key):

```env
GROQ_API_KEY=gsk_your_groq_api_key
GROQ_CHAT_MODEL=qwen/qwen3.8-27b

# Extraction mode: "auto", "semantic_lightweight", or "llm"
EXTRACTION_MODE=auto
LLM_MODEL=openai/gpt-oss-20b
```

### 4. (Optional) Seed Synthetic Demo Data

```bash
.venv/bin/python scripts/seed_demo_data.py
```

This inserts 12 synthetic memories across 5 topics (`Education`, `Career`, `Technical Skills`, `Projects`, `Preferences`) and runs a sample query.

### 5. Start the FastAPI Server

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open in your browser:
- **ChatGPT-style Demo UI**: `http://127.0.0.1:8000/ui`
- **Swagger Interactive API Docs**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health`

---

## Demo Guide (Groq Qwen Chat UI & Swagger)

### Option A — Interactive ChatGPT-like UI (`/ui`)

1. Open `http://127.0.0.1:8000/ui`.
2. Verify `GROQ_API_KEY` is in `.env` (or paste a temporary session key into the **Groq API Key** field in the top bar; model defaults to `qwen/qwen3.8-27b`).
3. Click **1. Seed profile message** and hit **Send**:
   - The right **Turn Trace** panel shows the extracted memories (`FACT`, `PREFERENCE`, etc.) persisted with `status = pending`.
4. Click **3. Query memories** and hit **Send**:
   - Observe **Retrieved Memories** with `semantic_similarity`, `utility_weight`, and `final_score`, plus Qwen's personalized response using the retrieved `memory_context`.
5. Click **Useful (+)** on a retrieved memory, then re-send the same query to see its updated `utility_weight` and `final_score` affect ranking.
6. Switch through the **All Memories**, **Hierarchy**, and **Consolidation** tabs to inspect persisted storage, `Topic → Subtopic` weights, and pending records.
7. Stop (`Ctrl+C`) and restart `uvicorn`, then open **All Memories** to confirm all memories and updated weights survived the restart.

### Option B — Swagger UI (`/docs`) or `curl`

Run the automated 8-step `curl` walkthrough against a running server:

```bash
bash scripts/sample_requests.sh
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, embedding model, and ChromaDB availability |
| `POST` | `/v1/interactions` | Extract candidate memories from conversation & insert as `pending` |
| `POST` | `/v1/memories` | Directly insert a single structured memory |
| `POST` | `/v1/memories/batch` | Directly insert a batch of structured memories |
| `POST` | `/v1/memories/search` | Semantic search with weighted ranking (`alpha`, `beta`, `top_k`, filters) |
| `POST` | `/v1/memories/{memory_id}/feedback` | Submit useful/unhelpful feedback & update bounded weights |
| `GET` | `/v1/memories/{memory_id}` | Fetch full memory record and metadata |
| `GET` | `/v1/memories` | List memories with optional `topic`, `subtopic`, and `status` filters |
| `GET` | `/v1/hierarchy` | View `Topic → Subtopic` hierarchy and utility weights |
| `POST` | `/v1/maintenance/consolidate` | Placeholder inspection reporting `pending` memories |
| `POST` | `/v1/demo/groq-chat` | Demo proxy forwarding prompt + `memory_context` to Groq Qwen |

---

## Running Tests

```bash
.venv/bin/pytest -v
```

**Observed Results (CPU)**:
- **Test suite**: `11 passed in 3.93s` covering extraction validity, LLM malformed/HTTP error fallback, append-first persistence, multi-topic hierarchy, synthetic retrieval accuracy, pending memory searchability, relevance dominance, bounded `[0, 1]` utility updates, feedback-driven rank shifts, and persistence across simulated app restarts.
- **Seed & retrieval benchmark**: `12` demo memories seeded in `415.65 ms`; sample 5-result weighted query executed in `57.96 ms`.

---

## Milestone Status & Future Work

| Capability | Current Status (20% Milestone) | Future Work |
| :--- | :--- | :--- |
| Memory Extraction | Baseline (`all-MiniLM-L6-v2` + rules / optional LLM) | Distilled/fine-tuned compact specialist extractor model |
| Insertion & Storage | Append-first `pending` persistence (ChromaDB + SQLite) | Automated hierarchical clustering & schema evolution |
| Retrieval & Ranking | Weighted cosine + utility ranking (`α=0.8, β=0.2`) | Learned/context-adaptive `α, β` and multi-hop retrieval |
| Feedback | Bounded step update (`[0.0, 1.0]`) + hierarchy mean | Temporal utility decay & reinforcement learning utility model |
| Consolidation | `ConsolidationInterface` + pending record inspection | Duplicate detection, conflict resolution, memory merging, selective forgetting |
# MEMORA
