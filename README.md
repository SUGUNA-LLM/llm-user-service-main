# LLM User Service

Query and chat service for RAG system. Handles user queries, retrieves relevant documents, and generates responses using LLM.

## Description

This service provides query and chat endpoints that use RAG (Retrieval-Augmented Generation) pipeline: semantic search, reranking, and LLM-based response generation.

## Setup

1. Create a `.env` file with your configuration:

```bash
cp .env.example .env
# Edit .env and set your DATABASE_URL and OPENROUTER_API_KEY
```

The `.env.example` file contains example formats for:

- Database connection (PostgreSQL with pgvector)
- OpenRouter API key for LLM access

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the service:

```bash
python run.py
```

Or with uvicorn directly:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

Service runs on `http://localhost:8001`

## Environment Variables

Create a `.env` file in the root directory with the following variables:

### Required

- `DATABASE_URL` - PostgreSQL connection string with pgvector extension

  - Format: `postgresql://username:password@host:port/database_name`
  - Example (local): `postgresql://postgres:password@localhost:5432/llm_user`
  - Example (AWS RDS): `postgresql://admin:password@your-rds-endpoint.region.rds.amazonaws.com:5432/postgres`

- `OPENROUTER_API_KEY` - OpenRouter API key for LLM access
  - Get your API key from https://openrouter.ai/
  - Example: `sk-or-v1-xxxxxxxxxxxxx`

### Optional

- `OPENROUTER_MODEL` - LLM model to use (default: `openai/gpt-3.5-turbo`)
  - Example: `openai/gpt-4`, `anthropic/claude-3-haiku`, etc.

## Check Health

```bash
curl http://localhost:8001/api/health
```

Expected response:

```json
{
  "status": "healthy",
  "database_connected": true,
  "query_expansion_available": false,
  "reranking_available": true,
  "llm_configured": true
}
```

## Test API Endpoints

### Get Service Info

```bash
curl http://localhost:8001/api/info
```

Expected response:

```json
{
  "service": "LLM User Service",
  "status": "running",
  "description": "Query and chat service for RAG system"
}
```

### Chat Endpoint

Simple chat interface that returns just the answer:

```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is GST?"}'
```

Expected response:

```json
{
  "status": "success",
  "answer": "GST (Goods and Services Tax) is..."
}
```

### Query Endpoint (Full RAG Pipeline)

Returns detailed response with retrieved chunks and metadata:

```bash
curl -X POST http://localhost:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query_text": "What is GST?"}'
```

Query parameters:

- `query_expansion_enabled` (default: `false`) - Enable query expansion (requires query_expansion module)
- `reranking_enabled` (default: `true`) - Enable reranking of results
- `limit` (default: `5`) - Number of chunks to retrieve

Example with parameters:

```bash
curl -X POST "http://localhost:8001/query?reranking_enabled=true&limit=5" \
  -H "Content-Type: application/json" \
  -d '{"query_text": "What is GST?"}'
```

Expected response:

```json
{
  "question": "What is GST?",
  "answer": "GST (Goods and Services Tax) is...",
  "chunks": [
    {
      "id": 1,
      "content": "GST is a comprehensive indirect tax...",
      "metadata": {...}
    }
  ],
  "query_expansion_enabled": false,
  "reranking_enabled": true,
  "latency_ms": 1234
}
```

## Features

- Query documents using semantic search (pgvector)
- Chat endpoint with RAG pipeline
- Reranking for improved relevance (optional)
- LLM-based response generation (OpenRouter)
- Query history tracking
- Language detection (supports Tamil and English)
- Multi-language responses

## API Endpoints

- `POST /chat` - Chat endpoint (returns answer only)
- `POST /query` - Query endpoint with full RAG pipeline (returns answer + chunks + metadata)
- `GET /api/health` - Health check
- `GET /api/info` - Service info
- `GET /api/diagnostics` - Detailed diagnostics

## Database Requirements

The service requires PostgreSQL with the `pgvector` extension. Ensure your database has:

1. `pgvector` extension installed:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

2. Required tables:

- `document_chunks` - Stores document chunks with embeddings
- `user_queries` - Stores user queries
- `query_responses` - Stores query responses

Tables are created automatically on first run if using `app/__init__.py` initialization.

## Notes

- Query expansion is optional and requires the `query_expansion` module (not included by default)
- Reranking uses CrossEncoder model which is downloaded automatically on first use
- The service requires documents to be ingested via `llm-ingestion-service` before queries can return results
