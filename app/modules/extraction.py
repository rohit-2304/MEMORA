"""Module 1: Lightweight Provider-Independent Memory Extraction."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import logging
import re
from typing import Optional

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from app.models.memory import CandidateMemory, MemoryType
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


@dataclass
class ConversationInput:
    """Normalized conversation turn passed to MemoryExtractor.extract()."""

    user_message: str
    assistant_response: str = ""
    conversation_context: list[str] = field(default_factory=list)
    conversation_id: str = "conv_default"


@dataclass
class ExtractionResult:
    """Extraction output paired with which extractor backend produced it."""

    candidates: list[CandidateMemory]
    extractor_used: str
    fallback_reason: Optional[str] = None


class _LLMCandidateEnvelope(BaseModel):
    """Schema used to strictly validate JSON returned by an external LLM."""

    memories: list[CandidateMemory]


class MemoryExtractor(ABC):
    """Provider-independent interface for memory extraction."""

    name: str = "base"

    @abstractmethod
    def extract(self, conversation: ConversationInput) -> list[CandidateMemory]:
        """Extract structured candidate memories from a conversation turn."""


class SemanticLightweightExtractor(MemoryExtractor):
    """CPU-lightweight baseline extractor powered by all-MiniLM-L6-v2 + linguistic rules.

    Note: This is an unsupervised/zero-shot semantic baseline (not a trained specialist model).
    It splits user utterances into atomic statements, classifies memory type using combined
    syntactic cues and MiniLM prototype similarity, and maps to Topic/Subtopic via cosine similarity.
    """

    name = "semantic_lightweight_minilm"

    _TYPE_PROTOTYPES: dict[MemoryType, str] = {
        MemoryType.FACT: "User background identity role degree location age university student occupation fact",
        MemoryType.PREFERENCE: "User likes prefers enjoys favorite style choice interested in preference",
        MemoryType.DECISION: "User decided chose selected committed agreed to adopt decision",
        MemoryType.EVENT: "User attended completed happened yesterday last week scheduled meeting event",
        MemoryType.GOAL: "User wants plans aims intends hoping target objective goal future milestone",
        MemoryType.SKILL: "User knows uses proficient experienced skilled in programming language framework tool",
    }

    _TAXONOMY_PROTOTYPES: list[tuple[str, str, str]] = [
        (
            "Education",
            "Academic Background",
            "university college degree engineering student studying semester coursework GPA academic",
        ),
        (
            "Career",
            "Technical Interests",
            "interested in research field machine learning systems backend engineering domain focus",
        ),
        (
            "Career",
            "Career Goals",
            "career plan job internship placement research goal future aim build startup",
        ),
        (
            "Technical Skills",
            "Programming Languages",
            "programming language Python Java C++ C# JavaScript TypeScript SQL Rust coding",
        ),
        (
            "Technical Skills",
            "AI & ML Frameworks",
            "PyTorch TensorFlow Transformers ChromaDB LangChain FastAPI neural network LLM RAG",
        ),
        (
            "Technical Skills",
            "Tools & Platforms",
            "Linux Docker Git VS Code PostgreSQL Redis AWS cloud API backend tools",
        ),
        (
            "Projects",
            "Project Work",
            "working on building implementing project prototype thesis capstone milestone architecture",
        ),
        (
            "Preferences",
            "Workflow & Communication",
            "prefer concise detailed dark mode editor format communication style schedule",
        ),
        (
            "Personal",
            "Events & Milestones",
            "yesterday today last week hackathon exam presentation deadline completed attended event",
        ),
        (
            "Personal",
            "General Background",
            "name lives in hometown hobbies daily routine personal life fact",
        ),
    ]

    _FILLER_PATTERNS = re.compile(
        r"^(hi|hello|hey|thanks|thank you|ok|okay|sure|got it|cool|great|bye|goodbye)[!.\s]*$",
        re.IGNORECASE,
    )

    _MEMORY_SIGNAL_PATTERNS = re.compile(
        r"\b(i\s+(?:am|'m|have|had|prefer|like|love|dislike|hate|use|used|know|want|need|plan|"
        r"intend|aim|decided|chose|built|created|work|study|live|attended|completed|joined)|"
        r"my\s+(?:name|goal|major|degree|project|favorite|preferred|background|interest|skill|team))\b",
        re.IGNORECASE,
    )

    def __init__(self, embedding_service: EmbeddingService) -> None:
        self.embedding_service = embedding_service
        self._type_keys = list(self._TYPE_PROTOTYPES.keys())
        self._type_embeddings: Optional[list[list[float]]] = None
        self._taxonomy_embeddings: Optional[list[list[float]]] = None

    def _ensure_prototypes(self) -> None:
        if self._type_embeddings is None:
            self._type_embeddings = self.embedding_service.embed_batch(
                [self._TYPE_PROTOTYPES[k] for k in self._type_keys]
            )
        if self._taxonomy_embeddings is None:
            self._taxonomy_embeddings = self.embedding_service.embed_batch(
                [desc for _, _, desc in self._TAXONOMY_PROTOTYPES]
            )

    def extract(self, conversation: ConversationInput) -> list[CandidateMemory]:
        text = conversation.user_message.strip()
        if not text:
            return []

        sentences = self._segment_sentences(text)
        candidate_sentences = [s for s in sentences if self._is_extractable_statement(s)]
        if not candidate_sentences:
            return []

        self._ensure_prototypes()
        assert self._type_embeddings is not None
        assert self._taxonomy_embeddings is not None

        normalized_statements = [self._normalize_statement(s) for s in candidate_sentences]
        stmt_embeddings = self.embedding_service.embed_batch(normalized_statements)

        candidates: list[CandidateMemory] = []
        for raw_stmt, norm_stmt, vec in zip(candidate_sentences, normalized_statements, stmt_embeddings):
            memory_type, type_conf = self._classify_memory_type(raw_stmt, vec)
            topic, subtopic, topic_conf = self._classify_topic_subtopic(vec)
            confidence = round(float(np.clip(0.55 * type_conf + 0.45 * topic_conf, 0.35, 0.96)), 3)

            candidates.append(
                CandidateMemory(
                    content=norm_stmt,
                    memory_type=memory_type,
                    topic=topic,
                    subtopic=subtopic,
                    confidence=confidence,
                    provenance=conversation.conversation_id,
                )
            )
        return candidates

    @staticmethod
    def _segment_sentences(text: str) -> list[str]:
        # Split on newlines or sentence terminators while preserving meaningful clauses
        raw_parts = re.split(r"(?<=[.!?;])\s+|\n+", text)
        parts: list[str] = []
        for part in raw_parts:
            cleaned = re.sub(r"^(?:user|assistant)\s*:\s*", "", part.strip(), flags=re.IGNORECASE)
            if cleaned:
                parts.append(cleaned)
        return parts

    def _is_extractable_statement(self, sentence: str) -> bool:
        stripped = sentence.strip()
        if len(stripped) < 8:
            return False
        if self._FILLER_PATTERNS.match(stripped):
            return False
        # Skip pure questions unless they state an explicit personal goal/preference
        if stripped.endswith("?") and not re.search(
            r"\b(i\s+(?:want|prefer|am|use)|my\s+(?:goal|project))\b", stripped, re.IGNORECASE
        ):
            return False
        if self._MEMORY_SIGNAL_PATTERNS.search(stripped):
            return True
        # Also retain declarative multi-word statements containing concrete verbs
        return len(stripped.split()) >= 5 and not stripped.endswith("?")

    @staticmethod
    def _normalize_statement(sentence: str) -> str:
        s = sentence.strip()
        # Convert first-person phrasing into clean third-person memory statements
        replacements: list[tuple[str, str]] = [
            (r"^I\s+am\b", "User is"),
            (r"^I'm\b", "User is"),
            (r"^I\s+was\b", "User was"),
            (r"^I\s+have\b", "User has"),
            (r"^I've\b", "User has"),
            (r"^I\s+prefer\b", "User prefers"),
            (r"^I\s+like\b", "User likes"),
            (r"^I\s+love\b", "User loves"),
            (r"^I\s+dislike\b", "User dislikes"),
            (r"^I\s+hate\b", "User dislikes"),
            (r"^I\s+enjoy\b", "User enjoys"),
            (r"^I\s+also\s+use\b", "User also uses"),
            (r"^I\s+also\s+know\b", "User also knows"),
            (r"^I\s+also\s+prefer\b", "User also prefers"),
            (r"^I\s+use\b", "User uses"),
            (r"^I\s+know\b", "User knows"),
            (r"^I\s+want\b", "User wants"),
            (r"^I\s+need\b", "User needs"),
            (r"^I\s+plan\b", "User plans"),
            (r"^I\s+intend\b", "User intends"),
            (r"^I\s+aim\b", "User aims"),
            (r"^I\s+work\b", "User works"),
            (r"^I\s+study\b", "User studies"),
            (r"^I\s+live\b", "User lives"),
            (r"^I\s+decided\b", "User decided"),
            (r"^I\s+chose\b", "User chose"),
            (r"^I\s+built\b", "User built"),
            (r"^I\s+created\b", "User created"),
            (r"^I\s+attended\b", "User attended"),
            (r"^I\s+completed\b", "User completed"),
            (r"^My\b", "User's"),
        ]
        for pattern, repl in replacements:
            updated = re.sub(pattern, repl, s, count=1, flags=re.IGNORECASE)
            if updated != s:
                s = updated
                break

        s = re.sub(r"\bmy\b", "their", s, flags=re.IGNORECASE)
        if s and not s.endswith((".", "!")):
            s = f"{s}."
        return s

    def _classify_memory_type(self, sentence: str, vec: list[float]) -> tuple[MemoryType, float]:
        assert self._type_embeddings is not None
        sims = self.embedding_service.cosine_similarity_matrix(vec, self._type_embeddings)

        # Combine semantic similarity with explicit linguistic cue boosts
        scores = {self._type_keys[i]: float(sims[i]) for i in range(len(self._type_keys))}
        lower = sentence.lower()

        if re.search(r"\b(prefer|favorite|rather|interested in)\b", lower):
            scores[MemoryType.PREFERENCE] += 0.50
        elif re.search(r"\b(like|love|enjoy|dislike)\b", lower):
            scores[MemoryType.PREFERENCE] += 0.35
        if re.search(r"\b(decided|chose|selected|agreed|will use|switching to)\b", lower):
            scores[MemoryType.DECISION] += 0.50
        if re.search(r"\b(goal|want to|plan to|aim|hoping to|target|preparing for)\b", lower):
            scores[MemoryType.GOAL] += 0.35
        if re.search(
            r"\b(know|proficient|experienced|skilled|familiar with|use python|use java|"
            r"programming|framework|fastapi|pytorch|tensorflow|docker|sql|c#)\b",
            lower,
        ):
            scores[MemoryType.SKILL] += 0.30
        if re.search(r"\b(yesterday|last week|last month|attended|completed|graduated|won|presented)\b", lower):
            scores[MemoryType.EVENT] += 0.35
        if re.search(r"\b(i am|i'm|student|major|live in|work at|degree|third-year|final-year)\b", lower):
            scores[MemoryType.FACT] += 0.25

        best_type = max(scores, key=scores.get)  # type: ignore[arg-type]
        raw_conf = float(np.clip(0.55 + scores[best_type] * 0.45, 0.4, 0.98))
        return best_type, raw_conf

    def _classify_topic_subtopic(self, vec: list[float]) -> tuple[str, str, float]:
        assert self._taxonomy_embeddings is not None
        sims = self.embedding_service.cosine_similarity_matrix(vec, self._taxonomy_embeddings)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim < 0.14:
            return "General", "General Notes", 0.55

        topic, subtopic, _ = self._TAXONOMY_PROTOTYPES[best_idx]
        conf = float(np.clip(0.5 + best_sim, 0.45, 0.96))
        return topic, subtopic, conf


class LLMJsonMemoryExtractor(MemoryExtractor):
    """Configurable OpenAI-compatible lightweight LLM extractor (e.g. Groq Llama-3.1-8B / Qwen).

    Reads credentials exclusively from configuration/env vars and validates JSON with Pydantic.
    """

    name = "llm_openai_compatible"

    _SYSTEM_PROMPT = (
        "You are a lightweight memory extraction specialist for an AI agent memory middleware.\n"
        "Extract atomic, durable user memories from the user message (using context if helpful).\n"
        "Return ONLY valid JSON matching:\n"
        '{"memories": [{"content": "...", "memory_type": "FACT|PREFERENCE|DECISION|EVENT|GOAL|SKILL", '
        '"topic": "...", "subtopic": "...", "confidence": 0.0-1.0}]}\n'
        "Rules:\n"
        "- Do not invent facts not present in the message.\n"
        "- Write each memory concisely in third person (e.g., 'User prefers Python...').\n"
        "- If there are no memorable facts/preferences/decisions/events/goals/skills, return {\"memories\": []}."
    )

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def extract(self, conversation: ConversationInput) -> list[CandidateMemory]:
        if not self.api_key:
            raise ValueError("LLM_API_KEY is not configured.")

        context_block = "\n".join(conversation.conversation_context[-4:])
        user_prompt = (
            f"Context:\n{context_block or '(none)'}\n\n"
            f"User message:\n{conversation.user_message}\n\n"
            f"Assistant response:\n{conversation.assistant_response or '(none)'}"
        )

        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()

        raw_content = data["choices"][0]["message"]["content"]
        parsed_json = self._parse_json_payload(raw_content)
        validated = _LLMCandidateEnvelope.model_validate(parsed_json)

        results: list[CandidateMemory] = []
        for item in validated.memories:
            item.provenance = conversation.conversation_id
            results.append(item)
        return results

    @staticmethod
    def _parse_json_payload(raw_text: str) -> dict:
        # Strip optional <think>...</think> reasoning or markdown code fences
        cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            # Recover JSON object/array if wrapped in brief conversational prose
            obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
            if not obj_match:
                raise
            obj = json.loads(obj_match.group(1))

        if isinstance(obj, list):
            return {"memories": obj}
        if isinstance(obj, dict) and "memories" in obj:
            return obj
        raise ValueError("LLM output JSON must contain a 'memories' list or be a JSON array.")


class HybridMemoryExtractor:
    """Selects LLM or lightweight CPU extraction and falls back safely on errors."""

    def __init__(
        self,
        mode: str,
        fallback_extractor: MemoryExtractor,
        llm_extractor: Optional[LLMJsonMemoryExtractor] = None,
    ) -> None:
        self.mode = mode
        self.fallback_extractor = fallback_extractor
        self.llm_extractor = llm_extractor

    def extract_with_meta(self, conversation: ConversationInput) -> ExtractionResult:
        use_llm = (
            self.llm_extractor is not None
            and bool(self.llm_extractor.api_key)
            and self.mode in {"auto", "llm"}
        )

        fallback_reason: Optional[str] = None
        if use_llm and self.llm_extractor is not None:
            try:
                candidates = self.llm_extractor.extract(conversation)
                logger.info(
                    "Extracted %d memories via LLM extractor '%s' (%s)",
                    len(candidates),
                    self.llm_extractor.model,
                    conversation.conversation_id,
                )
                return ExtractionResult(
                    candidates=candidates,
                    extractor_used=f"{self.llm_extractor.name}:{self.llm_extractor.model}",
                )
            except httpx.HTTPStatusError as exc:
                body_snippet = exc.response.text[:250].replace("\n", " ") if exc.response is not None else ""
                fallback_reason = f"{exc} | {body_snippet}".strip(" |")
                logger.warning(
                    "LLM extraction failed (%s); falling back to '%s'.",
                    fallback_reason,
                    self.fallback_extractor.name,
                )
            except (httpx.HTTPError, json.JSONDecodeError, ValidationError, ValueError, KeyError) as exc:
                fallback_reason = str(exc)
                logger.warning(
                    "LLM extraction failed (%s); falling back to '%s'.",
                    exc,
                    self.fallback_extractor.name,
                )
        elif self.mode == "semantic_lightweight":
            fallback_reason = "EXTRACTION_MODE=semantic_lightweight"
        elif self.llm_extractor is None or not self.llm_extractor.api_key:
            fallback_reason = "No LLM_API_KEY configured"

        candidates = self.fallback_extractor.extract(conversation)
        logger.info(
            "Extracted %d memories via lightweight fallback '%s' (%s)",
            len(candidates),
            self.fallback_extractor.name,
            conversation.conversation_id,
        )
        return ExtractionResult(
            candidates=candidates,
            extractor_used=self.fallback_extractor.name,
            fallback_reason=fallback_reason,
        )
