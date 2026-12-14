"""Environment-based configuration for the Memory Layer service."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(default="Specialist-Model Memory Layer", alias="APP_NAME")
    app_version: str = Field(default="0.2.0", alias="APP_VERSION")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Local persistent storage
    chroma_persist_dir: str = Field(default="./data/chroma_db", alias="CHROMA_PERSIST_DIR")
    hierarchy_db_path: str = Field(default="./data/hierarchy.db", alias="HIERARCHY_DB_PATH")

    # Embedding model
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL_NAME",
    )
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")

    # Retrieval defaults
    default_top_k: int = Field(default=5, ge=1, le=50, alias="DEFAULT_TOP_K")
    default_alpha: float = Field(default=0.8, ge=0.0, le=1.0, alias="DEFAULT_ALPHA")
    default_beta: float = Field(default=0.2, ge=0.0, le=1.0, alias="DEFAULT_BETA")

    # Utility & feedback rules
    initial_utility_weight: float = Field(default=0.5, ge=0.0, le=1.0, alias="INITIAL_UTILITY_WEIGHT")
    feedback_learning_rate: float = Field(default=0.1, ge=0.0, le=1.0, alias="FEEDBACK_LEARNING_RATE")
    unhelpful_decay_rate: float = Field(default=0.05, ge=0.0, le=1.0, alias="UNHELPFUL_DECAY_RATE")

    # Module 1: Extraction
    extraction_mode: Literal["auto", "llm", "semantic_lightweight"] = Field(
        default="auto",
        alias="EXTRACTION_MODE",
    )
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="LLM_BASE_URL")
    llm_model: str = Field(default="openai/gpt-oss-20b", alias="LLM_MODEL")
    llm_timeout_seconds: float = Field(default=20.0, gt=0.0, alias="LLM_TIMEOUT_SECONDS")

    # Optional Groq Qwen demo chat
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL")
    groq_chat_model: str = Field(default="qwen/qwen3.8-27b", alias="GROQ_CHAT_MODEL")

    def ensure_storage_dirs(self) -> None:
        """Create parent directories for local persistence if missing."""
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        Path(self.hierarchy_db_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
