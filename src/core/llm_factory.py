"""
src/core/llm_factory.py — LLM provider factory.

Supports: Google Gemini, OpenAI, Groq (OpenAI-compatible), Ollama (local).
Returns a LangChain BaseChatModel ready for use in chains.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_llm(provider: str | None = None) -> BaseChatModel:
    """
    Return a cached LLM instance for the given provider.

    Args:
        provider: One of 'gemini', 'openai', 'groq', 'ollama'.
                  Defaults to settings.llm_provider.

    Returns:
        LangChain BaseChatModel instance.
    """
    provider = provider or settings.llm_provider

    if provider == "gemini":
        return _get_gemini_llm()
    elif provider == "openai":
        return _get_openai_llm()
    elif provider == "groq":
        return _get_groq_llm()
    elif provider == "ollama":
        return _get_ollama_llm()
    else:
        raise ValueError(f"Unknown LLM provider: '{provider}'")


def _get_gemini_llm() -> BaseChatModel:
    """Google Gemini via langchain-google-genai."""
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        logger.info("Loading Gemini LLM: %s", settings.gemini_model)
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.3,
            streaming=True,
        )
    except ImportError as exc:
        raise ImportError(
            "langchain-google-genai is required. Run: pip install langchain-google-genai"
        ) from exc


def _get_openai_llm() -> BaseChatModel:
    """OpenAI ChatGPT via langchain-openai."""
    try:
        from langchain_openai import ChatOpenAI

        logger.info("Loading OpenAI LLM: %s", settings.openai_model)
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.3,
            streaming=True,
        )
    except ImportError as exc:
        raise ImportError(
            "langchain-openai is required. Run: pip install langchain-openai"
        ) from exc


def _get_groq_llm() -> BaseChatModel:
    """Groq ultra-fast inference (OpenAI-compatible API)."""
    try:
        from langchain_openai import ChatOpenAI

        logger.info("Loading Groq LLM: %s", settings.groq_model)
        return ChatOpenAI(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            temperature=0.3,
            streaming=True,
        )
    except ImportError as exc:
        raise ImportError(
            "langchain-openai is required for Groq. Run: pip install langchain-openai"
        ) from exc


def _get_ollama_llm() -> BaseChatModel:
    """Local Ollama model (no API key needed)."""
    try:
        from langchain_ollama import ChatOllama

        logger.info("Loading Ollama LLM: %s", settings.ollama_model)
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )
    except ImportError as exc:
        raise ImportError(
            "langchain-ollama is required. Run: pip install langchain-ollama"
        ) from exc
