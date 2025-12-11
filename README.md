# Agentic RAG System

A production-ready Retrieval-Augmented Generation system powered by **2-agent AI orchestration** using **100% Ollama** (no OpenAI required). Two specialized AI agents work together to understand queries, retrieve relevant documents, and synthesize accurate answers with source citations.

---

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [The Two Agents](#the-two-agents)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Document Sources](#document-sources)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Export/Import Data](#exportimport-data)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Features

- **100% Ollama** - No OpenAI API required (uses qwen2.5:3b for LLM, mxbai-embed-large for embeddings)
- **2-Agent Architecture** - Efficient routing and retrieval/synthesis
- **Native Mac GPU Support** - Metal acceleration for fast inference
- **Hybrid Search** - Semantic + keyword search with pgvector
- **Phoenix Tracing** - Full observability with Arize Phoenix
- **OpenWebUI Integration** - Beautiful chat interface out of the box
- **Export/Import** - Portable embeddings for easy deployment

---

## How It Works

This system uses **CrewAI** to orchestrate two specialized AI agents that work sequentially to answer questions from your documents.

```
User Question
     │
     ▼
┌─────────────────────┐
│   Document Router   │  "Which document category does this belong to?"
│       Agent         │  → Outputs JSON routing decision
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ Retriever &         │  "Let me search and synthesize..."
│ Synthesizer Agent   │  → Searches docs, creates answer with sources
└──────────┬──────────┘
           │
           ▼
     Final Answer
     + Sources
```

---

## The Two Agents

### Agent 1: Document Router

**Role:** Analyze queries and determine which documents to search

The Document Router examines each question and outputs a JSON routing decision. This prevents searching through irrelevant documents and improves response accuracy.

**Routing Categories:**
| Route | Documents | Example Queries |
|-------|-----------|-----------------|
| `hr` | HR Bylaws | "What is the annual leave policy?" |
| `infosec` | Information Security Standards | "What are the password requirements?" |
| `procurement_ariba` | Procurement Manual (SAP Ariba) | "How do I create a sourcing project?" |
| `procurement_business` | Procurement Manual (Business Process) | "What is the procurement workflow?" |
| `procurement_standards` | Abu Dhabi Procurement Standards | "What are the government regulations?" |
| `procurement_all` | All procurement docs | General procurement queries |
| `all` | All documents | Unclear/multi-topic queries |

**Output Format:**
```json
{
  "route": "procurement_ariba",
  "documents": ["PROC_MANUAL_ARIBA"],
  "justification": "Query relates to SAP Ariba system usage"
}
```

---

### Agent 2: Retriever & Synthesizer

**Role:** Retrieve relevant chunks and synthesize comprehensive answers

This agent:
1. Receives the routing decision from Agent 1
2. Searches the appropriate document(s) using hybrid search
3. Retrieves top-k relevant chunks with metadata
4. Synthesizes a comprehensive answer with source citations

**Features:**
- **Hybrid Search** - Combines semantic (vector) + keyword (BM25) search
- **Document Filtering** - Only searches routed documents
- **Source Citations** - Every answer includes file names and page numbers
- **Context Awareness** - Uses document section context for better answers

**Output Format:**
```
To submit a Purchase Requisition, follow these steps:

1. Navigate to the Requisition module in SAP Ariba
2. Click "Create Requisition" and select the appropriate category
3. Fill in the required fields including description and quantity
4. Submit for approval based on the Delegation of Authority

**Sources:**
- Procurement Manual (Ariba Aligned).PDF (Page 133, Section 2.6.2)
- Procurement Manual (Business Process).PDF (Page 99)
```

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACES                               │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐   │
│  │    OpenWebUI    │    │   REST Client   │    │       CLI       │   │
│  │  localhost:3000 │    │    (curl/etc)   │    │    main.py      │   │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘   │
└───────────┼──────────────────────┼──────────────────────┼────────────┘
            │                      │                      │
            └──────────────────────┼──────────────────────┘
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      FASTAPI SERVER (api.py)                          │
│                         localhost:8000                                │
│  ┌────────────────────────────────────────────────────────────────┐  │
│  │  /v1/chat/completions  │  /v1/models  │  /health  │  /memory/* │  │
│  └────────────────────────────────────────────────────────────────┘  │
│                                                                       │
│  Features:                                                            │
│  • OpenAI-compatible API          • Conversation memory               │
│  • Greeting detection             • Session management                │
│  • Phoenix tracing enabled        • Error handling                    │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    CREWAI ORCHESTRATION (crew.py)                     │
│                                                                       │
│        ┌──────────────────┐           ┌──────────────────┐           │
│        │  Document Router │           │   Retriever &    │           │
│        │      Agent       │  ──────▶  │   Synthesizer    │           │
│        │                  │  routing  │      Agent       │           │
│        │   (No tools)     │  decision │ (Retrieval Tool) │           │
│        └──────────────────┘           └──────────────────┘           │
│                                                                       │
│   Process: Sequential    │    LLM: Ollama qwen2.5:3b                 │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
                    ▼                               ▼
┌──────────────────────────────┐   ┌──────────────────────────────────┐
│     POSTGRESQL + PGVECTOR    │   │         OLLAMA (Native Mac)      │
│        localhost:5432        │   │         localhost:11434          │
│                              │   │                                  │
│  • Vector embeddings (1024d) │   │   LLM: qwen2.5:3b                │
│  • Hybrid search enabled     │   │   Embeddings: mxbai-embed-large  │
│  • Document metadata         │   │   Metal GPU acceleration         │
│  • Contextual chunks         │   │                                  │
└──────────────────────────────┘   └──────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    ARIZE PHOENIX (Observability)                      │
│                         localhost:6006                                │
│                                                                       │
│  • Request tracing            • Agent step visualization             │
│  • Token usage tracking       • Latency monitoring                   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

- Docker Desktop
- Ollama (native installation for GPU acceleration)

### 1. Clone and Configure

```bash
git clone <repository-url>
cd dge

# Create environment file
cp .env.docker.example .env.docker

# Edit configuration (defaults work out of the box)
nano .env.docker
```

### 2. Start Ollama (Native - for GPU acceleration)

```bash
# Install Ollama if not already installed
brew install ollama

# Pull required models
ollama pull qwen2.5:3b
ollama pull mxbai-embed-large

# Start Ollama server
ollama serve
```

### 3. Start Docker Services

```bash
# Start PostgreSQL, Phoenix, RAG API, and OpenWebUI
docker-compose up -d postgres phoenix rag-api open-webui
```

| Service | Port | Description |
|---------|------|-------------|
| PostgreSQL | 5432 | Vector database with pgvector |
| Arize Phoenix | 6006 | Observability dashboard |
| RAG API | 8000 | FastAPI server |
| OpenWebUI | 3000 | Chat interface |

### 4. Import Embeddings (if migrating from another machine)

```bash
./scripts/import_embeddings.sh
```

### 5. Verify

```bash
# Check API health
curl http://localhost:8000/health

# Test a query
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "agentic-rag",
    "messages": [{"role": "user", "content": "What is annual leave?"}]
  }'
```

### 6. Use OpenWebUI

1. Open http://localhost:3000
2. Select `agentic-rag` model
3. Start chatting!

---

## Document Sources

The system indexes 5 document sources:

| Document | Category | Content |
|----------|----------|---------|
| HR Bylaws | `hr` | Employee policies, leave, benefits, compensation |
| Information Security Standards | `infosec` | UAE NESA cybersecurity standards |
| Procurement Manual (Ariba) | `procurement_ariba` | SAP Ariba system usage guide |
| Procurement Manual (Business) | `procurement_business` | Procurement workflows and processes |
| Abu Dhabi Procurement Standards | `procurement_standards` | Government procurement regulations |

---

## API Reference

### Chat Completions (OpenAI-compatible)

```http
POST /v1/chat/completions
Content-Type: application/json

{
  "model": "agentic-rag",
  "messages": [
    {"role": "user", "content": "Your question here"}
  ],
  "session_id": "optional-session-id"
}
```

**Models:**
- `agentic-rag` - Standard queries
- `agentic-rag-memory` - With conversation memory

### Other Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/v1/models` | GET | List available models |
| `/config` | GET | Current configuration |
| `/memory/sessions` | GET | List active sessions |
| `/memory/{id}` | GET | Get session history |
| `/memory/{id}` | DELETE | Clear session |

---

## Configuration

### Environment Variables (.env.docker)

```bash
# LLM Configuration
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=qwen2.5:3b

# Embedding Configuration
EMBEDDING_PROVIDER=ollama
OLLAMA_EMBEDDING_MODEL=mxbai-embed-large
EMBED_DIM=1024

# Database (auto-configured in Docker)
DATABASE_URL=postgresql://postgres:postgres_password@postgres:5432/rag_db

# RAG Settings
RETRIEVAL_TOP_K=5
CHUNK_SIZE=512

# Phoenix Tracing
PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006
```

---

## Export/Import Data

### Export Embeddings (current machine)

```bash
./scripts/export_embeddings.sh
```

Creates:
- `data/exports/embeddings_ollama_YYYYMMDD_HHMMSS.sql` - Data file
- `data/exports/embeddings_schema.sql` - Schema file

### Import Embeddings (new machine)

```bash
# 1. Copy the dge/ folder to new machine
# 2. Start PostgreSQL
docker-compose up -d postgres

# 3. Import data
./scripts/import_embeddings.sh

# 4. Start remaining services
ollama serve  # In separate terminal
docker-compose up -d rag-api open-webui
```

---

## Evaluation

### RAGAS Evaluation

The system includes RAGAS evaluation using LlamaIndex + Ollama (no LangChain).

```bash
# Install evaluation dependencies
pip install -r evaluation/requirements-eval.txt

# Run demo evaluation (quick verification)
python evaluation/eval_ragas.py --demo

# Run full evaluation (takes time with Ollama)
python evaluation/eval_ragas.py --metrics faithfulness answer_relevancy --limit 5
```

**Metrics:**
- **Faithfulness** - Is the answer grounded in retrieved context? (target: > 0.8)
- **Answer Relevancy** - Does the answer address the question? (target: > 0.8)

---

## Project Structure

```
dge/
├── api.py                    # FastAPI server - main entry point
├── main.py                   # CLI entry point for testing
├── check_metadata.py         # Database metadata inspection
├── diagnose_db.py            # Database diagnostic utility
│
├── src/
│   ├── config/
│   │   └── settings.py       # Configuration management
│   │
│   ├── data_ingestion/
│   │   └── ingest_docling.py # Document ingestion with Docling
│   │
│   └── rag_system/
│       ├── agents.py         # Two AI agent definitions
│       ├── crew.py           # CrewAI workflow orchestration
│       ├── memory.py         # Conversation memory system
│       └── tools.py          # Document retrieval tool
│
├── evaluation/
│   ├── eval_ragas.py         # RAGAS evaluation script
│   ├── test_dataset.json     # Test questions
│   └── requirements-eval.txt # Evaluation dependencies
│
├── scripts/
│   ├── export_embeddings.sh  # Export embeddings from PostgreSQL
│   └── import_embeddings.sh  # Import embeddings to PostgreSQL
│
├── data/
│   ├── raw/                  # Place PDF documents here
│   ├── processed/            # Processed documents
│   └── exports/              # Exported embeddings
│
├── docker-compose.yml        # Docker services configuration
├── Dockerfile                # API container definition
├── docker-entrypoint.sh      # Container startup script
├── init-db.sql               # Database initialization
│
├── requirements.txt          # Python dependencies (local)
├── requirements-docker.txt   # Python dependencies (Docker)
│
├── .env.example              # Environment template (local)
└── .env.docker.example       # Environment template (Docker)
```

---

## Troubleshooting

### Slow Responses

If responses are slow (5+ minutes), Ollama might be running in Docker without GPU:

```bash
# Stop Docker's Ollama
docker-compose stop ollama

# Run Ollama natively (uses Metal GPU on Mac)
ollama serve

# Verify docker-compose.yml has:
# OLLAMA_BASE_URL=http://host.docker.internal:11434
```

### Container Issues

```bash
# View logs
docker logs crewai_rag_api --tail 50

# Rebuild API
docker-compose up -d --force-recreate --no-deps rag-api

# Restart all services
docker-compose restart
```

### Database Issues

```bash
# Run diagnostics
python diagnose_db.py

# Check database connection
docker-compose exec postgres psql -U postgres -d rag_db -c "\dt"

# Check row count
docker-compose exec postgres psql -U postgres -d rag_db \
  -c "SELECT COUNT(*) FROM data_rag_embeddings_ollama;"
```

### Phoenix Not Showing Traces

Ensure the rag-api container has these environment variables:
```bash
PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006
CREWAI_TELEMETRY_OPT_OUT=true
CREWAI_TRACING_ENABLED=false
```

---

## Version History

| Version | Description |
|---------|-------------|
| v1.0 | Initial release |
| v2.0-openai-ollama | OpenAI LLM + Ollama embeddings |
| v3.0-full-ollama | 100% Ollama, Mac Metal GPU support, code cleanup |

---

## License

MIT
