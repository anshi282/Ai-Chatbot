"""
src/core/rag_chain.py — LangChain Conversational RAG Pipeline (LCEL-based).

Uses the modern LangChain Expression Language (LCEL) pipeline which works
with both langchain >=0.2 and the new >=0.3 / >=1.x releases.

Architecture:
  User Query
      ↓
  Contextualize Query (with chat history)
      ↓
  Retrieve from ChromaDB (MMR)
      ↓
  Assemble Prompt (context + history + question)
      ↓
  LLM → Streaming Answer + Source Attribution
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Generator, List

from langchain_core.documents import Document

from src.config import settings
from src.core.llm_factory import get_llm
from src.core.vector_store import get_vector_store_manager

logger = logging.getLogger(__name__)


# ── Prompt Templates ──────────────────────────────────────────────────────────

CONTEXTUALIZE_Q_SYSTEM_PROMPT = """Given a chat history and the latest user question
which might reference context in the chat history, formulate a standalone question
which can be understood without the chat history. Do NOT answer the question,
just reformulate it if needed and otherwise return it as is."""

QA_SYSTEM_PROMPT = """You are an expert AI assistant with deep knowledge derived from \
the provided documents. Answer questions accurately and helpfully based on the context.

Guidelines:
- Base your answers primarily on the provided context.
- If the context does not contain enough information, say so clearly — do NOT hallucinate.
- When referencing specific information, mention the source document when relevant.
- For complex topics, structure your response with clear sections.
- Be conversational and professional.

Context:
{context}"""


# ── Response dataclass ────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """Holds a complete RAG pipeline response."""
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    query: str = ""


# ── RAG Chain Manager ─────────────────────────────────────────────────────────

class RAGChain:
    """
    Manages a conversational RAG chain using LangChain LCEL.

    Maintains conversation history manually as a list of (human, ai) message pairs.
    Uses ChromaDB for semantic retrieval and the configured LLM for generation.

    Usage:
        chain = RAGChain()
        response = chain.get_answer("What is RAG?")
        print(response.answer)
    """

    def __init__(
        self,
        collection_name: str | None = None,
        window_k: int = 5,
    ) -> None:
        self.collection_name = collection_name
        self.window_k = window_k
        self._chat_history: list[tuple[str, str]] = []  # (human, ai) pairs

    def _format_docs(self, docs: list[Document]) -> str:
        """Format retrieved documents into a single context string."""
        sections = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "")
            header = f"[Source {i}: {source}" + (f", page {page}" if page else "") + "]"
            sections.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(sections)

    def _format_history(self) -> str:
        """Format the recent chat history as a string for the prompt."""
        if not self._chat_history:
            return ""
        recent = self._chat_history[-self.window_k:]
        lines = []
        for human, ai in recent:
            lines.append(f"Human: {human}")
            lines.append(f"Assistant: {ai}")
        return "\n".join(lines)

    def get_answer(self, query: str) -> RAGResponse:
        """
        Synchronous RAG query — returns full answer + sources.

        Args:
            query: User's natural language question.

        Returns:
            RAGResponse with answer text and source document metadata.
        """
        try:
            llm = get_llm()
            vm = get_vector_store_manager()
            if self.collection_name:
                vm.switch_collection(self.collection_name)

            # 1. Retrieve relevant documents
            retriever = vm.get_retriever()
            docs: list[Document] = retriever.invoke(query)

            # 2. Build context and history
            context = self._format_docs(docs)
            history_str = self._format_history()

            # 3. Assemble prompt
            system_content = QA_SYSTEM_PROMPT.format(context=context)
            messages = self._build_messages(system_content, history_str, query)

            # 4. Invoke LLM
            result = llm.invoke(messages)
            answer = result.content if hasattr(result, "content") else str(result)

            # 5. Update history
            self._chat_history.append((query, answer))

            sources = _extract_sources(docs)
            return RAGResponse(answer=answer, sources=sources, query=query)

        except Exception as exc:
            logger.error("RAG chain error: %s", exc, exc_info=True)
            return RAGResponse(
                answer=f"Error generating response: {exc}",
                sources=[],
                query=query,
            )

    def _build_messages(
        self, system_content: str, history_str: str, query: str
    ) -> list:
        """Build a LangChain messages list."""
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        msgs: list = [SystemMessage(content=system_content)]

        if history_str:
            # Inject history as HumanMessage / AIMessage pairs
            for human, ai in self._chat_history[-self.window_k:-1]:  # exclude current
                msgs.append(HumanMessage(content=human))
                msgs.append(AIMessage(content=ai))

        msgs.append(HumanMessage(content=query))
        return msgs

    def clear_memory(self) -> None:
        """Clear conversation history."""
        self._chat_history.clear()
        logger.info("Conversation memory cleared.")

    def get_history(self) -> list[dict[str, str]]:
        """Return the conversation history as a list of dicts."""
        return [{"human": h, "ai": a} for h, a in self._chat_history]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_sources(source_docs: list[Document]) -> list[dict[str, Any]]:
    """Convert source Document objects to serializable dicts for display."""
    sources = []
    seen: set[tuple] = set()
    for doc in source_docs:
        meta = doc.metadata
        source_name = meta.get("source", "Unknown")
        key = (source_name, meta.get("page", ""))
        if key not in seen:
            seen.add(key)
            sources.append({
                "source": source_name,
                "page": meta.get("page", "N/A"),
                "chunk_index": meta.get("chunk_index", "N/A"),
                "preview": doc.page_content[:300].strip(),
            })
    return sources


# ── Module-level singleton ────────────────────────────────────────────────────

_rag_chain: RAGChain | None = None


def get_rag_chain() -> RAGChain:
    """Return the global RAGChain singleton."""
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain
