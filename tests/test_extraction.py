"""Tests for Module 1: Lightweight Memory Extraction and failure handling."""

import httpx

from app.models.memory import CandidateMemory, MemoryType
from app.modules.extraction import (
    ConversationInput,
    HybridMemoryExtractor,
    LLMJsonMemoryExtractor,
    SemanticLightweightExtractor,
)


def test_lightweight_extractor_produces_valid_structured_memories(shared_embedding_service):
    extractor = SemanticLightweightExtractor(shared_embedding_service)
    conv = ConversationInput(
        user_message=(
            "I am a third-year IT engineering student. "
            "I am interested in machine learning systems. "
            "I prefer Python for data engineering projects. "
            "My goal is to publish a systems paper before graduation."
        ),
        assistant_response="That sounds like a strong direction.",
        conversation_id="conv_extract_01",
    )

    candidates = extractor.extract(conv)

    assert len(candidates) >= 3
    for item in candidates:
        assert isinstance(item, CandidateMemory)
        assert item.content.startswith("User")
        assert isinstance(item.memory_type, MemoryType)
        assert item.topic
        assert item.subtopic
        assert 0.0 <= item.confidence <= 1.0
        assert item.provenance == "conv_extract_01"

    extracted_types = {c.memory_type for c in candidates}
    assert MemoryType.PREFERENCE in extracted_types
    assert MemoryType.GOAL in extracted_types


def test_lightweight_extractor_ignores_trivial_greetings(shared_embedding_service):
    extractor = SemanticLightweightExtractor(shared_embedding_service)
    conv = ConversationInput(user_message="Hello! Thanks, okay.", conversation_id="conv_noop")

    candidates = extractor.extract(conv)
    assert candidates == []


def test_invalid_llm_output_falls_back_safely(monkeypatch, shared_embedding_service):
    fallback = SemanticLightweightExtractor(shared_embedding_service)
    llm_extractor = LLMJsonMemoryExtractor(
        api_key="dummy-test-key",
        base_url="https://example.invalid/v1",
        model="llama-3.1-8b-instant",
    )

    class _FakeMalformedResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            # Malformed non-JSON output
                            "content": "Sure! Here are some thoughts: {not valid json"
                        }
                    }
                ]
            }

    def _mock_post(*_args, **_kwargs):
        return _FakeMalformedResponse()

    monkeypatch.setattr(httpx.Client, "post", _mock_post)

    hybrid = HybridMemoryExtractor(
        mode="auto",
        fallback_extractor=fallback,
        llm_extractor=llm_extractor,
    )
    conv = ConversationInput(
        user_message="I prefer FastAPI for building Python microservices.",
        conversation_id="conv_malformed",
    )

    result = hybrid.extract_with_meta(conv)
    assert result.extractor_used == fallback.name
    assert len(result.candidates) == 1
    assert result.candidates[0].memory_type == MemoryType.PREFERENCE


def test_llm_http_failure_falls_back_safely(monkeypatch, shared_embedding_service):
    fallback = SemanticLightweightExtractor(shared_embedding_service)
    llm_extractor = LLMJsonMemoryExtractor(
        api_key="dummy-test-key",
        base_url="https://example.invalid/v1",
        model="llama-3.1-8b-instant",
    )

    def _mock_post_error(*_args, **_kwargs):
        raise httpx.ConnectError("Simulated network failure")

    monkeypatch.setattr(httpx.Client, "post", _mock_post_error)

    hybrid = HybridMemoryExtractor(
        mode="llm",
        fallback_extractor=fallback,
        llm_extractor=llm_extractor,
    )
    conv = ConversationInput(
        user_message="I decided to use ChromaDB for local vector storage.",
        conversation_id="conv_neterr",
    )

    result = hybrid.extract_with_meta(conv)
    assert result.extractor_used == fallback.name
    assert len(result.candidates) == 1
    assert result.candidates[0].memory_type == MemoryType.DECISION
