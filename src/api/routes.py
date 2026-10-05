"""
src/api/routes.py — FastAPI route handlers for the RAG chatbot.

Endpoints:
  GET    /api/v1/health        — Health check + ChromaDB stats
  GET    /api/v1/stats         — Vector store collection statistics
  POST   /api/v1/chat          — Single-turn RAG query
  POST   /api/v1/documents     — Ingest documents from a file/folder path
  POST   /api/v1/upload        — Upload & ingest a document file (multipart)
  DELETE /api/v1/collection    — Delete the current ChromaDB collection
"""
from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.config import settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1")


# ── Request / Response Models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")
    collection: str | None = Field(None, description="Optional ChromaDB collection name override.")


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[dict[str, Any]]
    collection: str


class IngestRequest(BaseModel):
    path: str = Field(..., description="Absolute or relative path to a file or directory.")
    collection: str | None = Field(None, description="Optional collection override.")


class IngestResponse(BaseModel):
    message: str
    stats: dict[str, Any]
    collection: str


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    embedding_provider: str
    chroma_stats: dict[str, Any]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check returning system configuration and ChromaDB stats."""
    try:
        from src.core.vector_store import get_vector_store_manager
        stats = get_vector_store_manager().get_stats()
    except Exception:
        stats = {"error": "ChromaDB unavailable"}

    return HealthResponse(
        status="ok",
        version="1.0.0",
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        chroma_stats=stats,
    )


@router.get("/stats", tags=["System"])
async def get_stats():
    """Return detailed ChromaDB collection statistics."""
    try:
        from src.core.vector_store import get_vector_store_manager
        return get_vector_store_manager().get_stats()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/chat", response_model=ChatResponse, tags=["RAG"])
async def chat(request: ChatRequest):
    """
    Single-turn RAG query with conversation memory.

    Returns the LLM answer + retrieved source document metadata.
    """
    try:
        from src.core.rag_chain import get_rag_chain
        chain = get_rag_chain()
        if request.collection:
            from src.core.vector_store import get_vector_store_manager
            get_vector_store_manager().switch_collection(request.collection)

        response = chain.get_answer(request.question)
        return ChatResponse(
            question=request.question,
            answer=response.answer,
            sources=response.sources,
            collection=settings.chroma_collection,
        )
    except Exception as exc:
        logger.error("Chat error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/documents", response_model=IngestResponse, tags=["Documents"])
async def ingest_documents(request: IngestRequest, background_tasks: BackgroundTasks):
    """
    Ingest documents from a file or directory path into ChromaDB.

    Supports: PDF, TXT, Markdown, CSV, DOCX.
    """
    path = Path(request.path)
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Path not found: {request.path}",
        )

    try:
        from src.core.document_loader import ingest_path
        from src.core.vector_store import get_vector_store_manager

        vm = get_vector_store_manager()
        if request.collection:
            vm.switch_collection(request.collection)

        chunks, stats = ingest_path(path)
        vm.add_documents(chunks)

        return IngestResponse(
            message=f"Successfully ingested {stats['total_chunks']} chunks from {stats['files_loaded']} file(s).",
            stats=stats,
            collection=vm.collection_name,
        )
    except Exception as exc:
        logger.error("Ingest error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/upload", response_model=IngestResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document file (multipart/form-data) and ingest it into ChromaDB.

    Supports: PDF, TXT, Markdown, CSV, DOCX.
    This endpoint is used by the Web Chat UI for drag-and-drop uploads.
    """
    allowed_suffixes = {".pdf", ".txt", ".md", ".csv", ".docx", ".doc"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_suffixes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: '{suffix}'. Allowed: {', '.join(sorted(allowed_suffixes))}",
        )

    # Write upload to a temp file with the original extension
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {exc}")
    finally:
        await file.close()

    try:
        from src.core.document_loader import ingest_path
        from src.core.vector_store import get_vector_store_manager

        vm = get_vector_store_manager()
        chunks, stats = ingest_path(tmp_path)
        vm.add_documents(chunks)

        return IngestResponse(
            message=f"Successfully ingested {stats['total_chunks']} chunks from '{file.filename}'.",
            stats=stats,
            collection=vm.collection_name,
        )
    except Exception as exc:
        logger.error("Upload ingest error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)  # clean up temp file


@router.delete("/collection", tags=["Documents"])
async def delete_collection(collection: str | None = None):
    """Delete a ChromaDB collection (irreversible)."""
    try:
        from src.core.vector_store import get_vector_store_manager
        vm = get_vector_store_manager()
        if collection:
            vm.switch_collection(collection)
        name = vm.collection_name
        vm.delete_collection()
        return {"message": f"Collection '{name}' deleted successfully."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
