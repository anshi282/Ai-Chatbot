"""
src/core/embeddings.py — Embedding model factory.

Supports HuggingFace (local), Google Gemini, and OpenAI embeddings.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from langchain_core.embeddings import Embeddings

from src.config import settings

logger = logging.getLogger(__name__)

EmbeddingProvider = Literal["hf", "google", "openai"]


@lru_cache(maxsize=1)
def get_embeddings(provider: EmbeddingProvider | None = None) -> Embeddings:
    """
    Return a cached embedding model instance.

    Args:
        provider: One of 'hf', 'google', 'openai'. Defaults to config value.

    Returns:
        LangChain Embeddings instance.
    """
    provider = provider or settings.embedding_provider

    if provider == "hf":
        return _get_hf_embeddings()
    elif provider == "google":
        return _get_google_embeddings()
    elif provider == "openai":
        return _get_openai_embeddings()
    else:
        raise ValueError(f"Unknown embedding provider: '{provider}'")


def _get_hf_embeddings() -> Embeddings:
    """HuggingFace sentence-transformers (local, free, no API key)."""
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings

        model_name = settings.hf_embedding_model
        logger.info("Loading HuggingFace embeddings: %s", model_name)
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for HF embeddings. "
            "Run: pip install sentence-transformers"
        ) from exc


def _get_google_embeddings() -> Embeddings:
    """Google Generative AI embeddings (requires GOOGLE_API_KEY)."""
    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        logger.info("Loading Google Generative AI embeddings.")
        return GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=settings.google_api_key,
        )
    except ImportError as exc:
        raise ImportError(
            "langchain-google-genai is required for Google embeddings. "
            "Run: pip install langchain-google-genai"
        ) from exc


def _get_openai_embeddings() -> Embeddings:
    """OpenAI text-embedding-3-small (requires OPENAI_API_KEY)."""
    try:
        from langchain_openai import OpenAIEmbeddings

        logger.info("Loading OpenAI embeddings.")
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=settings.openai_api_key,
        )
    except ImportError as exc:
        raise ImportError(
            "langchain-openai is required for OpenAI embeddings. "
            "Run: pip install langchain-openai"
        ) from exc
