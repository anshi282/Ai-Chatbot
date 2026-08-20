"""
src/api/server.py — FastAPI application factory.

Usage:
    python main.py --server          (default: 0.0.0.0:8000)
    uvicorn src.api.server:app --reload
"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.config import settings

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

# ── Register routes ───────────────────────────────────────────────────────────
app.include_router(router)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint — quick status check."""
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
