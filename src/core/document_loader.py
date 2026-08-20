"""
src/core/document_loader.py — Multi-format document loading & chunking.

Supports: PDF, TXT, Markdown, CSV, DOCX.
Returns LangChain Document chunks ready for embedding.

Uses `langchain_community` loaders which are compatible with
both the old langchain >=0.2 and new langchain-community >=0.3.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings

logger = logging.getLogger(__name__)

# ── Supported extensions ──────────────────────────────────────────────────────
# We use string keys to the loader class names to allow lazy imports
# and avoid crashing on missing optional dependencies.
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".csv", ".docx"}


def load_documents(path: str | Path) -> List[Document]:
    """
    Load all documents from a file or directory.

    Args:
        path: Path to a single file or a directory of files.

    Returns:
        List of raw LangChain Document objects (unchunked).
    """
    path = Path(path)
    docs: List[Document] = []

    if path.is_dir():
        files = [f for f in path.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS]
        if not files:
            raise ValueError(f"No supported documents found in directory: {path}")
        for file_path in files:
            docs.extend(_load_single_file(file_path))
    elif path.is_file():
        docs.extend(_load_single_file(path))
    else:
        raise FileNotFoundError(f"Path does not exist: {path}")

    logger.info("Loaded %d raw document pages/sections from '%s'.", len(docs), path)
    return docs


def _load_single_file(file_path: Path) -> List[Document]:
    """Load a single file using the appropriate LangChain loader."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        logger.warning("Unsupported file type '%s', skipping: %s", ext, file_path)
        return []

    try:
        docs = _get_loader(file_path, ext)
        for doc in docs:
            doc.metadata["source"] = file_path.name
            doc.metadata["file_path"] = str(file_path)
        logger.info("  → Loaded %d sections from '%s'", len(docs), file_path.name)
        return docs
    except Exception as exc:
        logger.error("Failed to load '%s': %s", file_path, exc)
        return []


def _get_loader(file_path: Path, ext: str) -> List[Document]:
    """Route to the correct loader based on file extension."""
    if ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader
        return PyPDFLoader(str(file_path)).load()

    elif ext == ".txt":
        # Plain text — read directly for compatibility
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        return [Document(page_content=text, metadata={"source": file_path.name})]

    elif ext == ".md":
        # Markdown — read as text for broad compatibility
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        return [Document(page_content=text, metadata={"source": file_path.name})]

    elif ext == ".csv":
        from langchain_community.document_loaders import CSVLoader
        return CSVLoader(str(file_path)).load()

    elif ext == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader
        return Docx2txtLoader(str(file_path)).load()

    return []


def chunk_documents(
    documents: List[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """
    Split documents into overlapping chunks for embedding.

    Args:
        documents: Raw Document objects from loaders.
        chunk_size: Override config chunk size.
        chunk_overlap: Override config chunk overlap.

    Returns:
        List of chunked Document objects with enriched metadata.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        chunk.metadata["chunk_count"] = len(chunks)

    logger.info(
        "Chunked %d documents → %d chunks (size=%d, overlap=%d).",
        len(documents),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def ingest_path(path: str | Path) -> tuple[List[Document], dict]:
    """
    Convenience function: load + chunk a path and return stats.

    Returns:
        Tuple of (chunks, stats_dict) for display in TUI / CLI.
    """
    raw_docs = load_documents(path)
    chunks = chunk_documents(raw_docs)

    stats = {
        "files_loaded": len({d.metadata.get("source", "") for d in raw_docs}),
        "raw_pages": len(raw_docs),
        "total_chunks": len(chunks),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    return chunks, stats
