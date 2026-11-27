"""Application settings, read from environment variables or a .env file."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # LLM
    # "claude" (Anthropic API), "local" (free model via LM Studio or Ollama),
    # or "extractive" (no LLM, returns the best passage).
    generator: Literal["claude", "local", "extractive"] = "claude"
    claude_model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high"] = "medium"
    max_tokens: int = 4096
    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")

    # Local model (OpenAI-compatible endpoint). LM Studio: http://localhost:1234/v1,
    # Ollama: http://localhost:11434/v1
    local_base_url: str = "http://localhost:1234/v1"
    local_model: str = "qwen2.5-1.5b-instruct"
    local_timeout: float = 180.0

    # Retrieval
    embeddings: Literal["default", "hashing"] = "default"
    chroma_dir: str = "data/chroma"
    collection: str = "documents"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5

    # Uploads
    max_upload_mb: int = 20
    sample_docs_dir: str = "data/sample_docs"


@lru_cache
def get_settings() -> Settings:
    return Settings()
