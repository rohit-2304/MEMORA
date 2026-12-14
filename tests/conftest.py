"""Shared pytest fixtures for Memory Layer tests."""

from pathlib import Path

import pytest

from app.config import Settings
from app.modules.storage import MemoryStorage
from app.services.embedding_service import EmbeddingService
from app.services.memory_engine import MemoryEngine


@pytest.fixture(scope="session")
def shared_embedding_service() -> EmbeddingService:
    """Load all-MiniLM-L6-v2 once per test session to keep CPU tests fast."""
    service = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
    )
    # Trigger lazy load once
    _ = service.embed_text("warmup embedding")
    return service


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    """Provide isolated temporary ChromaDB and SQLite paths for each test."""
    return Settings(
        chroma_persist_dir=str(tmp_path / "chroma_db"),
        hierarchy_db_path=str(tmp_path / "hierarchy.db"),
        extraction_mode="semantic_lightweight",
        llm_api_key="",
        groq_api_key="",
        default_alpha=0.8,
        default_beta=0.2,
        initial_utility_weight=0.5,
        feedback_learning_rate=0.1,
        unhelpful_decay_rate=0.05,
    )


@pytest.fixture
def memory_engine(
    isolated_settings: Settings,
    shared_embedding_service: EmbeddingService,
):
    """Create a MemoryEngine backed by isolated temp storage and shared CPU embedder."""
    engine = MemoryEngine(isolated_settings)
    # Reuse already-loaded CPU model across tests
    engine.embedding_service = shared_embedding_service
    engine.inserter.embedding_service = shared_embedding_service
    engine.retriever.embedding_service = shared_embedding_service
    engine.extractor.fallback_extractor.embedding_service = shared_embedding_service
    yield engine
    engine.close()


@pytest.fixture
def isolated_storage(isolated_settings: Settings):
    """Provide standalone MemoryStorage for low-level persistence tests."""
    storage = MemoryStorage(
        chroma_persist_dir=isolated_settings.chroma_persist_dir,
        hierarchy_db_path=isolated_settings.hierarchy_db_path,
        initial_utility_weight=isolated_settings.initial_utility_weight,
    )
    yield storage
    storage.close()
