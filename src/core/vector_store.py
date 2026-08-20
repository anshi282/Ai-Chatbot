"""
src/core/vector_store.py — ChromaDB persistence, collection management, and retriever.

Provides:
  - VectorStoreManager: singleton-style class wrapping ChromaDB.
  - add_documents(): embed & persist document chunks.
  - get_retriever(): return a LangChain retriever (MMR or similarity).
  - get_stats(): return collection statistics for TUI status bar.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.config import settings
from src.core.embeddings import get_embeddings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages a persistent ChromaDB vector store collection."""

    def __init__(
        self,
        collection_name: str | None = None,
        persist_dir: str | Path | None = None,
    ) -> None:
        self.collection_name = collection_name or settings.chroma_collection
        self.persist_dir = str(persist_dir or settings.chroma_persist_path)
        self._store: Chroma | None = None

    # ── Internal initialization ───────────────────────────────────────────────

    def _get_store(self) -> Chroma:
        """Lazily initialize or return the ChromaDB store."""
        if self._store is None:
            embeddings = get_embeddings()
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=embeddings,
                persist_directory=self.persist_dir,
            )
            logger.info(
                "ChromaDB store ready — collection='%s', dir='%s'",
                self.collection_name,
                self.persist_dir,
            )
        return self._store

    # ── Public interface ──────────────────────────────────────────────────────

    def add_documents(self, chunks: list[Document]) -> int:
        """
        Embed and persist document chunks into ChromaDB.

        Returns:
            Number of chunks added.
        """
        store = self._get_store()
        store.add_documents(chunks)
        logger.info("Added %d chunks to collection '%s'.", len(chunks), self.collection_name)
        return len(chunks)

    def get_retriever(
        self,
        search_type: str | None = None,
        k: int | None = None,
    ):
        """
        Return a LangChain retriever from the vector store.

        Args:
            search_type: 'similarity' or 'mmr'.
            k: Number of results to retrieve.
        """
        store = self._get_store()
        search_type = search_type or settings.retriever_search_type
        k = k or settings.retriever_k

        search_kwargs: dict[str, Any] = {"k": k}
        if search_type == "mmr":
            search_kwargs["fetch_k"] = k * 3  # MMR candidate pool

        return store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs,
        )

    def similarity_search_with_scores(
        self, query: str, k: int | None = None
    ) -> list[tuple[Document, float]]:
        """
        Run a similarity search and return (document, score) pairs.
        Used to show citation scores in the TUI sources drawer.
        """
        store = self._get_store()
        k = k or settings.retriever_k
        results = store.similarity_search_with_relevance_scores(query, k=k)
        return results

    def get_stats(self) -> dict[str, Any]:
        """Return collection statistics for the TUI status bar."""
        store = self._get_store()
        try:
            count = store._collection.count()
        except Exception:
            count = 0

        return {
            "collection": self.collection_name,
            "persist_dir": self.persist_dir,
            "total_chunks": count,
        }

    def list_collections(self) -> list[str]:
        """List all available ChromaDB collection names."""
        try:
            import chromadb

            client = chromadb.PersistentClient(path=self.persist_dir)
            return [c.name for c in client.list_collections()]
        except Exception as exc:
            logger.warning("Could not list collections: %s", exc)
            return [self.collection_name]

    def switch_collection(self, collection_name: str) -> None:
        """Switch to a different ChromaDB collection."""
        self.collection_name = collection_name
        self._store = None  # Reset so it reinitializes on next access
        logger.info("Switched to collection: '%s'", collection_name)

    def delete_collection(self) -> None:
        """Delete the current collection (destructive!)."""
        try:
            import chromadb

            client = chromadb.PersistentClient(path=self.persist_dir)
            client.delete_collection(self.collection_name)
            self._store = None
            logger.warning("Deleted collection: '%s'", self.collection_name)
        except Exception as exc:
            logger.error("Failed to delete collection: %s", exc)


# Module-level singleton
_manager: VectorStoreManager | None = None


def get_vector_store_manager() -> VectorStoreManager:
    """Return the global VectorStoreManager singleton."""
    global _manager
    if _manager is None:
        _manager = VectorStoreManager()
    return _manager
