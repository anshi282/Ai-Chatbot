"""
src/config.py — Central configuration using Pydantic Settings.

Reads values from .env file first, then environment variables.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ───────────────────────────────────────────────────────────────────
    llm_provider: Literal["gemini", "openai", "groq", "ollama"] = "gemini"

    # Google Gemini
    google_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Groq
    groq_api_key: str = ""
    groq_model: str = "llama3-8b-8192"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_provider: Literal["hf", "google", "openai"] = "hf"
    hf_embedding_model: str = "all-MiniLM-L6-v2"

    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str = "ai_chatbot"

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retriever_k: int = 5
    retriever_search_type: Literal["similarity", "mmr"] = "mmr"

    # ── REST API ──────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── Derived helpers ───────────────────────────────────────────────────────
    @property
    def chroma_persist_path(self) -> Path:
        return Path(self.chroma_persist_dir).resolve()

    def active_api_key(self) -> str:
        """Return the API key for the active LLM provider."""
        mapping = {
            "gemini": self.google_api_key,
            "openai": self.openai_api_key,
            "groq": self.groq_api_key,
            "ollama": "",
        }
        return mapping.get(self.llm_provider, "")

    def active_model_name(self) -> str:
        """Return the model name for the active LLM provider."""
        mapping = {
            "gemini": self.gemini_model,
            "openai": self.openai_model,
            "groq": self.groq_model,
            "ollama": self.ollama_model,
        }
        return mapping.get(self.llm_provider, "unknown")


# Singleton settings instance used project-wide.
settings = Settings()
