"""
src/api/server.py — FastAPI application factory.

Usage:
    python main.py --server          (default: 0.0.0.0:8000)
    uvicorn src.api.server:app --reload
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.config import settings

# Absolute path to the static/ directory (sibling of src/)
STATIC_DIR = Path(__file__).resolve().parents[2] / "static"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI Chatbot — RAG REST API",
    description=(
        "Generative AI Assistant powered by RAG (Retrieval-Augmented Generation), "
        "LangChain, and ChromaDB vector store.\n\n"
        "**Features:**\n"
        "- Multi-turn conversational chat with memory\n"
        "- Semantic document retrieval (ChromaDB + MMR)\n"
        "- Multi-format document ingestion (PDF, TXT, MD, CSV, DOCX)\n"
        "- Pluggable LLM providers: Gemini, OpenAI, Groq, Ollama"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register API routes ────────────────────────────────────────────────────────
app.include_router(router)


# ── Serve Web UI ───────────────────────────────────────────────────────────────
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    logger.info("Serving Web UI from: %s", STATIC_DIR)
else:
    logger.warning("static/ directory not found — Web UI will not be served")


@app.get("/", tags=["Root"], include_in_schema=False)
async def root():
    """Serve the Web Chat UI (index.html) at the root URL."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file), media_type="text/html")
    # Fallback JSON if UI is missing
    return {
        "message": "AI Chatbot RAG API is running.",
        "docs": "/docs",
        "health": "/api/v1/health",
        "provider": settings.llm_provider,
    }


def launch_server() -> None:
    """Launch the FastAPI server with uvicorn."""
    import uvicorn

    logger.info(
        "Starting API server at http://%s:%d — Docs: http://%s:%d/docs",
        settings.api_host, settings.api_port,
        settings.api_host, settings.api_port,
    )
    uvicorn.run(
        "src.api.server:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
        log_level="info",
    )
