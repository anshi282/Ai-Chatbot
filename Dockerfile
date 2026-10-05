# ==============================================================================
# Dockerfile for AI Chatbot (FastAPI RAG Backend)
# ==============================================================================
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/cache/huggingface \
    PORT=8000

WORKDIR /app

# Install system dependencies (build tools, curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download the default HuggingFace embedding model to bake it into the image
# This ensures zero cold-start delay and offline readiness on container launch
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application source code, sample data, and Web UI
COPY src/ /app/src/
COPY sample_data/ /app/sample_data/
COPY static/ /app/static/
COPY main.py /app/main.py

# Create directory for ChromaDB persistence and cache
RUN mkdir -p /app/chroma_db /app/cache/huggingface

# Expose API port
EXPOSE 8000

# Healthcheck against the FastAPI health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/api/v1/health || exit 1

# Launch the FastAPI REST API server via Uvicorn (dynamically binds to Render's $PORT)
CMD ["sh", "-c", "uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
