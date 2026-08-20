# Introduction to Retrieval-Augmented Generation (RAG)

## What is RAG?

Retrieval-Augmented Generation (RAG) is an AI framework that enhances Large Language Models (LLMs)
by retrieving relevant information from external knowledge bases before generating a response.

Instead of relying solely on the knowledge baked into the model during training, RAG systems:
1. **Retrieve** relevant documents from a vector database using semantic similarity search.
2. **Augment** the LLM prompt with the retrieved context.
3. **Generate** an accurate, context-aware response grounded in real data.

## Benefits of RAG

- **Reduces hallucinations**: Answers are grounded in retrieved real documents.
- **Domain-specific knowledge**: Works with private/custom knowledge bases.
- **No retraining needed**: Simply ingest new documents to update the knowledge base.
- **Source attribution**: Can cite exact documents used to generate the answer.
- **Sub-second retrieval**: Vector databases like ChromaDB allow extremely fast semantic search.

## RAG Pipeline Components

### 1. Document Ingestion
Documents (PDF, TXT, DOCX, etc.) are loaded, cleaned, and split into overlapping text chunks.
Each chunk captures a coherent section of information.

### 2. Embedding
Each text chunk is converted into a high-dimensional numeric vector using an embedding model
(e.g., `sentence-transformers/all-MiniLM-L6-v2`, OpenAI `text-embedding-3-small`, or Google's embedding API).
Semantically similar texts produce vectors that are close in the embedding space.

### 3. Vector Storage (ChromaDB)
Embeddings are stored in ChromaDB — a high-performance persistent vector database.
ChromaDB supports:
- Fast approximate nearest-neighbor (ANN) search
- Metadata filtering
- Persistent storage across sessions
- Multiple named collections

### 4. Retrieval
When a user asks a question, the question itself is embedded using the same embedding model.
ChromaDB retrieves the top-K most similar chunks using cosine similarity or MMR (Maximal Marginal Relevance).

### 5. Generation
The retrieved chunks are inserted into the LLM prompt as context.
The LLM generates a response grounded in this context rather than hallucinating.

## LangChain Overview

LangChain is a framework for building LLM-powered applications. Key components:

- **Chains**: Sequences of LLM calls, prompts, and tools.
- **Memory**: Stores conversation history for multi-turn dialogues.
- **Retrievers**: Abstractions over vector stores for semantic document retrieval.
- **Prompts**: Template management for building effective LLM prompts.
- **Callbacks**: Streaming tokens, logging, monitoring.

## ChromaDB Deep Dive

ChromaDB is an open-source embedding database designed for AI applications:

- **Local persistence**: Stores data on disk — no external server needed.
- **Collections**: Named namespaces for organizing different knowledge bases.
- **Embedding functions**: Pluggable embedding providers (HuggingFace, OpenAI, Google).
- **Filtering**: Query by metadata filters alongside vector similarity.
- **Python-native**: Simple Pythonic API, no SQL required.

## MMR — Maximal Marginal Relevance

MMR is a retrieval strategy that balances:
- **Relevance**: Documents must be semantically similar to the query.
- **Diversity**: Avoids returning redundant documents that say the same thing.

Instead of returning the top-5 most similar chunks (which might all repeat the same info),
MMR returns diverse chunks that collectively cover the topic from multiple angles.
