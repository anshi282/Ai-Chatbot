# AI Chatbot - Generative AI Assistant (RAG + LangChain + ChromaDB)

> **A powerful conversational AI assistant that reads your own documents and answers questions based on them.**
> It uses RAG (Retrieval-Augmented Generation), LangChain, and ChromaDB -- like an expert assistant that only answers from your files.

---

## What Does This Project Do?

If you have PDF files, text documents, or any knowledge base and you want an AI to answer questions **only from those documents** -- this is the project for you.

**Real-world use cases:**
- A company uploads its HR policy PDF -> employees ask questions -> AI answers based on that policy
- A student uploads their notes -> uses AI for revision
- A developer uploads a codebase -> AI explains the code

---

## Architecture (How It Works)

```
+----------------------------------------------------------------+
|                   USER (Terminal / REST API)                   |
+------------------------+---------------------------------------+
                         |
              +----------v----------+
              |   Textual TUI App   |  <-- Interactive terminal interface
              |   (main_screen.py)  |      (cyberpunk dark theme)
              +----------+----------+
                         |
     +-------------------v---------------------------------------+
     |                  RAG Pipeline (Core Engine)               |
     |                                                           |
     |  1. USER ASKS A QUESTION                                  |
     |       |                                                   |
     |       v                                                   |
     |  2. EMBEDDING -- Convert question to a vector             |
     |     using the all-MiniLM-L6-v2 model                     |
     |       |                                                   |
     |       v                                                   |
     |  3. RETRIEVAL -- Search ChromaDB for similar              |
     |     chunks using the MMR algorithm                        |
     |       |                                                   |
     |       v                                                   |
     |  4. CONTEXT ASSEMBLY -- Insert retrieved chunks           |
     |     into the LLM prompt                                   |
     |       |                                                   |
     |       v                                                   |
     |  5. GENERATION -- LLM (Gemini/Groq/OpenAI)               |
     |     generates an answer based on the context              |
     |       |                                                   |
     |       v                                                   |
     |  6. CITATION -- Show which file and chunk the             |
     |     answer was sourced from                               |
     +-----------------------------------------------------------+
                         |
     +-------------------v---------------------------------------+
     |              ChromaDB (Vector Store)                      |
     |                                                           |
     |  * Documents are split into text chunks                   |
     |  * Each chunk is converted into a vector                  |
     |  * Saved locally on disk  (./chroma_db/)                  |
     |  * No re-processing needed on restart                     |
     +-----------------------------------------------------------+
```

### Data Flow -- Document Ingestion

```
PDF / TXT / MD / DOCX / CSV File
        |
        v
   Document Loader  (load_documents)
        |
        v
   Text Splitter  (1000 char chunks, 200 overlap)
        |
        v
   Embedding Model  (all-MiniLM-L6-v2)  -->  384-dim vectors
        |
        v
   ChromaDB  (vector store --> ./chroma_db/)
```

### Data Flow -- Query / Chat

```
User Question
        |
        v
   Embed Question --> vector
        |
        v
   ChromaDB MMR Search --> Top-5 relevant chunks
        |
        v
   LangChain Prompt Assembly (context + chat history)
        |
        v
   LLM  (Gemini / Groq / OpenAI / Ollama)
        |
        v
   Answer + Source Citations
        |
        v
   TUI Chat Bubble / REST API Response
```

---

## Directory Structure -- Every File Explained

```
Ai-Chatbot/
|
+-- main.py                    <-- Main entry point of the project (run this file)
+-- requirements.txt           <-- List of all required Python packages
+-- .env.example               <-- Template for API keys (copy this to create .env)
+-- README.md                  <-- This documentation file
+-- chatbot.log                <-- Application logs (auto-generated at runtime)
|
+-- chroma_db/                 <-- ChromaDB database folder (auto-created)
|   +-- ...                        (created after ingesting documents)
|
+-- sample_data/               <-- Demo documents (ingest these to test the app)
|   +-- rag_overview.md        <-- Overview document on RAG, LangChain, ChromaDB
|   +-- python_ai_reference.txt<-- Python AI development quick reference guide
|
+-- src/                       <-- All source code lives here
    |
    +-- __init__.py            <-- Python package marker
    +-- config.py              <-- Central configuration file
    |                              (API keys, model names, ChromaDB path,
    |                               chunk size -- everything controlled from here)
    |
    +-- core/                  <-- Core AI Engine (RAG pipeline)
    |   +-- __init__.py
    |   |
    |   +-- document_loader.py <-- Document Loading & Chunking
    |   |                          Purpose : Loads PDF, TXT, MD, CSV, DOCX files
    |   |                                    and splits them into 1000-char chunks
    |   |                          Functions:
    |   |                            - load_documents(path)  --> raw docs
    |   |                            - chunk_documents(docs) --> chunks
    |   |                            - ingest_path(path)     --> chunks + stats
    |   |
    |   +-- embeddings.py      <-- Embedding Model Factory
    |   |                          Purpose : Converts text to numeric vectors
    |   |                          Providers:
    |   |                            - 'hf'     --> HuggingFace all-MiniLM-L6-v2 (FREE, local)
    |   |                            - 'google' --> Google embedding-001
    |   |                            - 'openai' --> text-embedding-3-small
    |   |
    |   +-- vector_store.py    <-- ChromaDB Manager
    |   |                          Purpose : Saves and retrieves vectors in ChromaDB
    |   |                          Key features:
    |   |                            - add_documents()     --> embed and store chunks
    |   |                            - get_retriever()     --> MMR or similarity search
    |   |                            - get_stats()         --> stats for TUI status bar
    |   |                            - switch_collection() --> switch knowledge base
    |   |
    |   +-- llm_factory.py     <-- LLM Provider Factory
    |   |                          Purpose : Initializes the AI language model
    |   |                          Providers:
    |   |                            - 'gemini' --> Google Gemini (gemini-1.5-flash)
    |   |                            - 'groq'   --> Groq (llama3-8b, ULTRA FAST + FREE)
    |   |                            - 'openai' --> OpenAI GPT-4o-mini
    |   |                            - 'ollama' --> Local model (completely offline)
    |   |
    |   +-- rag_chain.py       <-- LangChain RAG Pipeline (MAIN ENGINE)
    |                              Purpose : Connects all components together
    |                                - Fetches context from the retriever
    |                                - Maintains chat history across turns
    |                                - Generates the answer via the LLM
    |                                - Extracts source citations
    |                              Key class  : RAGChain
    |                              Key method : get_answer(query) --> RAGResponse
    |
    +-- tui/                   <-- Terminal User Interface (TUI)
    |   +-- __init__.py
    |   |
    |   +-- app.py             <-- TUI Application Root
    |   |                          Purpose : Configures and launches the Textual app
    |   |                            - Applies the CSS theme
    |   |                            - Mounts the MainScreen
    |   |                            - Provides the launch_tui() entry point
    |   |
    |   +-- screens/           <-- All TUI screens are defined here
    |   |   +-- __init__.py
    |   |   |
    |   |   +-- main_screen.py <-- Main Chat Screen (most important TUI file)
    |   |   |                      Layout:
    |   |   |                      +----------------------+----------------+
    |   |   |                      |  CHAT HISTORY        |  SIDEBAR       |
    |   |   |                      |  (user/AI bubbles)   |  [Ingest]      |
    |   |   |                      |                      |  [Sources]     |
    |   |   |                      |                      |  [Settings]    |
    |   |   |                      |                      |  [Clear]       |
    |   |   |                      |                      |  [Export]      |
    |   |   |                      |                      +----------------+
    |   |   |                      |                      |  DB Stats      |
    |   |   |                      +----------------------+                |
    |   |   |                      |  [Input Box]  [Send] |                |
    |   |   |                      +----------------------+----------------+
    |   |   |
    |   |   +-- ingest_modal.py  <-- Document Ingestion Dialog
    |   |   |                        Purpose : A popup where you enter a file path
    |   |   |                                  and documents get indexed into ChromaDB
    |   |   |                                  Shows a progress bar and ingestion stats
    |   |   |
    |   |   +-- sources_modal.py <-- RAG Source Inspector
    |   |   |                        Purpose : Displays the documents retrieved
    |   |   |                                  for the last query
    |   |   |                                  (source, page, chunk index, preview)
    |   |   |
    |   |   +-- settings_modal.py<-- Runtime Settings Dialog
    |   |                            Purpose : Change API keys, model name, and
    |   |                                      collection name without restarting
    |   |                                      Changes are saved to the .env file
    |   |
    |   +-- styles/
    |       +-- theme.tcss      <-- Cyberpunk Dark TUI Theme
    |                               Textual CSS file -- purple/cyan accent colors,
    |                               glassmorphism-style borders, hover effects
    |
    +-- api/                   <-- REST API (FastAPI)
        +-- __init__.py
        |
        +-- routes.py          <-- API Route Handlers
        |                          Endpoints:
        |                            GET  /api/v1/health     --> Health check
        |                            GET  /api/v1/stats      --> ChromaDB stats
        |                            POST /api/v1/chat       --> RAG query
        |                            POST /api/v1/documents  --> Document ingest
        |                            DEL  /api/v1/collection --> Delete collection
        |
        +-- server.py          <-- FastAPI App Factory
                                   Purpose : Creates the FastAPI app, adds CORS
                                             middleware, and starts the uvicorn server
```

---

## Step-by-Step Setup Guide

### Prerequisites
- **Python 3.10 or higher** must be installed
- **Internet connection** (required to download models on first run)
- **An API Key** (see free options below)

---

### Step 1: Navigate to the Project Folder

```bash
cd "C:\Users\DELL PC\Desktop\Ai-Chatbot"
```

---

### Step 2: (Optional but Recommended) Create a Virtual Environment

This keeps your system Python clean and avoids version conflicts:

```bash
# Create virtual environment
python -m venv venv

# Activate it (Windows)
venv\Scripts\activate

# You will see (venv) in your terminal prompt -- it is now active
```

---

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> Note: The first install takes a few minutes because PyTorch (~122MB) and
> sentence-transformers are downloaded.

---

### Step 4: Configure Your API Key

```bash
# Copy the example file
copy .env.example .env
```

Open the `.env` file and add your API key:

```env
# Choose ONLY ONE provider:

# Option 1: Google Gemini (Recommended -- Free tier available)
LLM_PROVIDER=gemini
GOOGLE_API_KEY=AIza...your_key_here

# Option 2: Groq (Best free option -- Ultra fast!)
# LLM_PROVIDER=groq
# GROQ_API_KEY=gsk_...your_key_here

# Option 3: OpenAI
# LLM_PROVIDER=openai
# OPENAI_API_KEY=sk-...your_key_here

# Option 4: Ollama (Completely offline -- no API key needed)
# LLM_PROVIDER=ollama
```

#### Where to Get Free API Keys

| Provider | Free Tier | Link |
|----------|-----------|------|
| **Google Gemini** | Yes (generous) | [aistudio.google.com](https://aistudio.google.com/app/apikey) |
| **Groq** | Yes (ultra-fast) | [console.groq.com](https://console.groq.com) |
| **OpenAI** | Limited ($5 credit) | [platform.openai.com](https://platform.openai.com/api-keys) |
| **Ollama** | Completely free (local) | Install from [ollama.ai](https://ollama.ai) |

---

### Step 5: Launch the TUI

```bash
python main.py tui
```

After running this command, an **interactive chat interface** will open in your terminal.

---

### Step 6: Ingest Your Documents (Required Step!)

**From inside the TUI** (Recommended):
1. Press `Ctrl+I`
2. Enter the file or folder path (e.g., `./sample_data`)
3. Click the "Ingest" button
4. Wait for the green "Ingestion complete!" message

**Or from the command line** (Headless mode):
```bash
# Ingest the sample documents (for testing)
python main.py ingest ./sample_data

# Ingest your own files
python main.py ingest "C:/path/to/your/documents"
python main.py ingest "C:/path/to/single_file.pdf"
```

> Note: On the first run, the HuggingFace embedding model (~22MB) is automatically
> downloaded and cached. All subsequent runs will be instant.

---

### Step 7: Start Chatting!

Type your question in the input box at the bottom of the TUI and press **Enter**.

**Example questions to try:**
- "What is RAG and how does it work?"
- "What are the benefits of ChromaDB?"
- "Explain MMR retrieval"

---

## TUI Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+I` | Open the document ingestion dialog |
| `Ctrl+S` | View retrieved sources for the last query |
| `Ctrl+,` | Open settings (change API key, model, collection) |
| `Ctrl+L` | Clear chat history and AI memory |
| `Ctrl+E` | Export the full chat to a Markdown file |
| `Ctrl+Q` | Quit the application |
| `Enter`  | Send the message |

---

## REST API Usage (Advanced)

If you want to use the API programmatically:

### Start the API Server

```bash
python main.py server
# Server runs at:           http://localhost:8000
# Swagger UI (API docs):    http://localhost:8000/docs
```

### API Endpoints

#### 1. Health Check
```bash
curl http://localhost:8000/api/v1/health
```

#### 2. Ingest Documents
```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Content-Type: application/json" \
  -d "{\"path\": \"./sample_data\"}"
```

#### 3. Ask a Question (RAG Query)
```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is RAG?\"}"
```

#### 4. View Vector Store Stats
```bash
curl http://localhost:8000/api/v1/stats
```

---

## Command Line (CLI) Reference

```bash
# Launch the TUI (default)
python main.py tui
python main.py            # same as above

# Launch the REST API server
python main.py server

# Ingest documents without opening the TUI
python main.py ingest ./sample_data
python main.py ingest "C:/Users/you/Documents/my_notes.pdf"

# Ask a one-shot question without the TUI
python main.py query "What is LangChain?"

# Enable verbose / debug logging
python main.py --verbose tui
python main.py --verbose ingest ./sample_data
```

---

## Configuration Options (.env File)

```env
# -- LLM Provider ---------------------------------------------------
LLM_PROVIDER=gemini          # gemini | openai | groq | ollama

# Google Gemini
GOOGLE_API_KEY=AIza...
GEMINI_MODEL=gemini-1.5-flash

# Groq
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama3-8b-8192

# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# Ollama (local, no key needed)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

# -- Embeddings -----------------------------------------------------
EMBEDDING_PROVIDER=hf        # hf | google | openai
HF_EMBEDDING_MODEL=all-MiniLM-L6-v2   # Free, runs locally

# -- ChromaDB -------------------------------------------------------
CHROMA_PERSIST_DIR=./chroma_db        # Where to save the database
CHROMA_COLLECTION=ai_chatbot          # Name of the collection

# -- Chunking (Advanced) --------------------------------------------
CHUNK_SIZE=1000              # Maximum characters per chunk
CHUNK_OVERLAP=200            # Overlap between consecutive chunks

# -- Retrieval ------------------------------------------------------
RETRIEVER_K=5                # Number of chunks to retrieve per query
RETRIEVER_SEARCH_TYPE=mmr    # mmr | similarity

# -- API Server -----------------------------------------------------
API_HOST=0.0.0.0
API_PORT=8000
```

---

## Supported File Formats

| Extension | File Type | Notes |
|-----------|-----------|-------|
| `.pdf` | PDF documents | All pages are loaded |
| `.txt` | Plain text | UTF-8 encoding |
| `.md` | Markdown | Headings and content are preserved |
| `.csv` | CSV data files | Tabular data rows loaded as chunks |
| `.docx` | Word documents | Text is extracted from the document |

---

## LLM Providers Comparison

| Provider | Model | Speed | Cost | Internet Required |
|----------|-------|-------|------|-------------------|
| **Google Gemini** | gemini-1.5-flash | Fast | Free tier | Yes |
| **Groq** | llama3-8b-8192 | Ultra-fast | Free tier | Yes |
| **OpenAI** | gpt-4o-mini | Fast | Paid | Yes |
| **Ollama** | llama3 | Medium | Free | No (Local) |

---

## Common Problems & Solutions

### Problem 1: `ModuleNotFoundError: No module named 'langchain'`
```bash
# Solution: Install the dependencies
pip install -r requirements.txt
```

### Problem 2: `GOOGLE_API_KEY not found` or `Invalid API Key`
```bash
# Solution: Add the correct key to your .env file
copy .env.example .env
# Then open .env and set: GOOGLE_API_KEY=your_actual_key
```

### Problem 3: Empty or irrelevant answers
```bash
# Solution: Ingest your documents first
python main.py ingest ./sample_data
# Or press Ctrl+I inside the TUI
```

### Problem 4: First run is very slow
> This is expected behavior. The `all-MiniLM-L6-v2` model (~22MB) is downloaded once
> and cached locally. All subsequent runs will be instant.

### Problem 5: Special characters not showing correctly in terminal
```bash
# Use Windows Terminal or PowerShell -- avoid the old CMD
# Download Windows Terminal: https://aka.ms/terminal
```

---

## Technologies Used

| Technology | Version | Role |
|------------|---------|------|
| **Python** | 3.10+ | Programming language |
| **LangChain** | 1.3+ | RAG pipeline framework |
| **ChromaDB** | 1.5+ | Persistent vector database |
| **sentence-transformers** | 6.0+ | Local HuggingFace embeddings |
| **Textual** | 8.2+ | Terminal UI framework |
| **Rich** | 15+ | Beautiful terminal output |
| **FastAPI** | 0.111+ | REST API framework |
| **PyTorch** | 2.13+ | ML backend for embeddings |
| **Pydantic** | 2.0+ | Settings and data validation |

---

## Quick Start (5 Steps)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your API key
copy .env.example .env
# Open .env and set your API key

# 3. Ingest sample documents
python main.py ingest ./sample_data

# 4. Launch the TUI
python main.py tui

# 5. Ask questions!
# Type your question --> Press Enter --> Get AI answer with source citations
```

---

> Made with Python, LangChain, ChromaDB & Textual
