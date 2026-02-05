# 🚀 Complete RAG Pipeline Workflow Documentation

## Table of Contents
1. [High-Level Architecture](#high-level-architecture)
2. [End-to-End Request Flow](#end-to-end-request-flow)
3. [Detailed Component Breakdown](#detailed-component-breakdown)
4. [Data Flow Diagrams](#data-flow-diagrams)
5. [Error Handling & Fallbacks](#error-handling--fallbacks)
6. [Performance Metrics](#performance-metrics)

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         CLIENT (Browser/Frontend)                        │
│                                                                           │
│  POST /chat or POST /api/user/chat                                       │
│  { "question": "What is GST?" }                                         │
└────────────────────────────┬────────────────────────────────────────────┘
                             │ HTTP Request
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    FastAPI Application (app/main.py)                     │
│                                                                           │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │  Router Registration:                                             │   │
│  │  • /chat → chat() handler                                       │   │
│  │  • /api/user/chat → chat() handler                             │   │
│  │  • /query → query_rag() handler                                │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              RAG Pipeline Orchestrator (app/routes/chat.py)             │
│                                                                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │  1. Query    │→ │  2. Query    │→ │  3. Hybrid   │→ │  4. Content│ │
│  │  Normalize   │  │  Expansion   │  │  Retrieval   │  │  Prep      │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └───────────┘ │
│                                                                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │  5. Prompt   │→ │  6. LLM Call │→ │  7. Post-     │→ │  8. Save  │ │
│  │  Building    │  │  (OpenRouter)│  │  Processing   │  │  Response │ │
│  └──────────────┘  └──────────────┘  └──────────────┘  └───────────┘ │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        │                    │                    │
        ▼                    ▼                    ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│   PostgreSQL  │  │  OpenRouter   │  │   Monitoring  │
│   Database    │  │     API       │  │    Service    │
│               │  │               │  │               │
│ • user_queries│  │ • Mistral-7B  │  │ • Metrics     │
│ • responses   │  │ • Chat API    │  │ • Latency     │
│ • chunks      │  │ • Tokens      │  │ • Sessions    │
└───────────────┘  └───────────────┘  └───────────────┘
```

---

## End-to-End Request Flow

### Visual Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          STEP 1: HTTP REQUEST                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ POST /chat
                                    │ { "question": "What is GST?" }
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py::chat()                                                │
│  ────────────────────────────────────────────────────────────────────────  │
│  • Extract: question = payload.get("question")                             │
│  • Generate: session_id = "03022026-abc12345"                             │
│  • Create: QueryCreate(query_text=question, session_id=...)               │
│  • Delegate: await query_rag(...)                                          │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 2: QUERY NORMALIZATION & SAVE                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py::query_rag()                                           │
│  ────────────────────────────────────────────────────────────────────────  │
│  • question = payload.get_question_text()  # From schemas.QueryCreate      │
│  • query_row = crud.create_query(db, payload)  # Save to DB               │
│                                                                             │
│  app/crud.py::create_query()                                               │
│  ────────────────────────────────────────────────────────────────────────  │
│  • INSERT INTO user_queries (query_text, session_id, ...)                 │
│  • Returns: query_row (with id, timestamp, etc.)                            │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 3: QUERY EXPANSION (Optional)                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ query_expansion_enabled=True (default)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/services/query_expansion_service.py                                    │
│  ────────────────────────────────────────────────────────────────────────  │
│  • expansion_service = get_expansion_service()  # Singleton                │
│  • strategy = parse_strategy("hybrid")  # From env or param                │
│  • expansion_result = expansion_service.expand(                            │
│      query=question,                                                       │
│      strategy=ExpansionStrategy.hybrid,                                    │
│      max_tokens=200,                                                       │
│      use_important_words=True                                              │
│    )                                                                        │
│                                                                             │
│  Output:                                                                    │
│  • expanded_query = "What is GST? Goods and Services Tax..."               │
│  • important_words = ["GST", "tax", "compliance"]                          │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 4: EMBEDDING GENERATION                            │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py (module-level)                                         │
│  ────────────────────────────────────────────────────────────────────────  │
│  embedding_model = SentenceTransformer("all-MiniLM-L6-v2")                │
│                                                                             │
│  query_embedding = await asyncio.to_thread(                                │
│      embedding_model.encode, expanded_query                                │
│  )                                                                          │
│  query_embedding = query_embedding.tolist()  # [0.123, -0.456, ...]      │
│                                                                             │
│  Output: 384-dimensional vector (all-MiniLM-L6-v2)                          │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 5: KNOWLEDGE BASE RETRIEVAL                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
                    ▼                               ▼
        ┌───────────────────────┐      ┌───────────────────────┐
        │  HYBRID RETRIEVAL     │      │  DENSE SEARCH ONLY     │
        │  (if enabled)         │      │  (fallback/default)     │
        └───────────────────────┘      └───────────────────────┘
                    │                               │
                    │                               │
                    ▼                               ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/hybrid_retrievel/hybrid_retrievel.py                                   │
│  ────────────────────────────────────────────────────────────────────────  │
│  IF hybrid_retrieval_enabled=True:                                          │
│    • sparse_retriever = BM25SparseRetriever(docs)  # BM25 index            │
│    • hybrid_results = hybrid_retrieve(                                     │
│        db=db,                                                              │
│        query=expanded_query,                                               │
│        query_embedding=query_embedding,                                    │
│        sparse_retriever=sparse_retriever,                                  │
│        k=search_limit  # 30 if reranking, else 5                           │
│      )                                                                      │
│                                                                             │
│  ELSE:                                                                      │
│    • chunks = semantic_search(db, query_embedding, top_k=search_limit)     │
│                                                                             │
│  app/vector_search.py::semantic_search()                                   │
│  ────────────────────────────────────────────────────────────────────────  │
│  SQL: SELECT id, chunk_text, metadata                                      │
│       FROM document_chunks                                                 │
│       WHERE embedding IS NOT NULL                                         │
│       ORDER BY embedding <=> (:query_embedding)::vector                     │
│       LIMIT :top_k                                                         │
│                                                                             │
│  Returns: List[Dict] with id, text, content, metadata                      │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 6: CONTENT PREPARATION                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py::query_rag()                                            │
│  ────────────────────────────────────────────────────────────────────────  │
│                                                                             │
│  6.1 MERGE: Normalize chunk structure                                      │
│  ────────────────────────────────────────────────────────────────────────  │
│  • Extract: chunk_text from text/content/chunk_text/doc.content            │
│  • Build: normalized_chunk = {id, text, content, metadata, score}          │
│  • Filter: Remove empty chunks                                             │
│                                                                             │
│  6.2 RERANK (if reranking_enabled=True):                                  │
│  ────────────────────────────────────────────────────────────────────────  │
│  • chunks = rerank_chunks(question, chunks, top_k=limit,                   │
│                          reranker_type="cross-encoder")                    │
│  • Uses: app/services/reranking_service.py                                │
│  • Rerankers: CrossEncoder, Cohere, BGE, LLM-based                        │
│                                                                             │
│  6.3 TRIM: chunks = chunks[:limit]  # Final top-k                         │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 7: CONTEXT BUILDING                                 │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py::query_rag()                                            │
│  ────────────────────────────────────────────────────────────────────────  │
│  MAX_CONTEXT_CHARS = 8000                                                   │
│  MAX_CHUNKS_FOR_CONTEXT = 5                                                 │
│                                                                             │
│  For each chunk:                                                            │
│    • Extract: source, doc_type, chunk_id from metadata                    │
│    • Format: "[Source: filename.pdf] [ID: 123] [Type: GST]\n{chunk_text}"  │
│    • Truncate: chunk_text to MAX_CHUNK_CHARS (1500) if needed             │
│    • Append: block to context_parts                                        │
│    • Stop: if total length > MAX_CONTEXT_CHARS                             │
│                                                                             │
│  context = "".join(context_parts)                                          │
│                                                                             │
│  Output: Multi-chunk context string with source headers                     │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 8: PROMPT TEMPLATE CONSTRUCTION                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/services/prompt_templates.py::build_prompt_from_template()             │
│  ────────────────────────────────────────────────────────────────────────  │
│  prompt = build_prompt_from_template(                                      │
│      template_id="rag",                                                    │
│      params={                                                               │
│          "retrieved_context": context,                                      │
│          "user_query": question,                                            │
│          "template_ids_note": "APPLICABLE FORMATS: ..."                    │
│      }                                                                      │
│  )                                                                          │
│                                                                             │
│  Template "rag" (from PROMPT_LIBRARY):                                     │
│  ────────────────────────────────────────────────────────────────────────  │
│  "You are a senior Indian Tax, GST, and Compliance Advisor.                │
│                                                                             │
│   KNOWLEDGE BASE CONTEXT:                                                   │
│   {retrieved_context}                                                       │
│                                                                             │
│   USER QUESTION:                                                            │
│   {user_query}                                                              │
│                                                                             │
│   ... [formatting instructions] ...                                        │
│                                                                             │
│   Now produce the final formatted answer."                                  │
│                                                                             │
│  Output: Complete prompt string ready for LLM                              │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 9: LLM API CALL (OpenRouter)                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/services/openrouter.py::call_openrouter_chat()                        │
│  ────────────────────────────────────────────────────────────────────────  │
│                                                                             │
│  9.1 PROMPT PARSING:                                                        │
│  ────────────────────────────────────────────────────────────────────────  │
│  • If "SYSTEM ROLE:" in prompt:                                            │
│    - Extract system_content (rules only)                                    │
│    - Extract context_section (KB data)                                     │
│    - Extract user_question_section                                         │
│    - Combine: user_content = context + user_question                        │
│  • Else: user_content = prompt_text (entire prompt)                        │
│                                                                             │
│  9.2 LANGUAGE DETECTION:                                                   │
│  ────────────────────────────────────────────────────────────────────────  │
│  • If Tamil detected: Add Tamil system message                              │
│  • max_tokens = 2500 (Tamil) or 2000 (default)                             │
│                                                                             │
│  9.3 API REQUEST:                                                           │
│  ────────────────────────────────────────────────────────────────────────  │
│  POST https://openrouter.ai/api/v1/chat/completions                         │
│  {                                                                          │
│    "model": "mistralai/mistral-7b-instruct",                               │
│    "messages": [                                                           │
│      {"role": "system", "content": system_content},                        │
│      {"role": "user", "content": user_content}                            │
│    ],                                                                       │
│    "temperature": 0.3,                                                     │
│    "max_tokens": 2000                                                       │
│  }                                                                          │
│                                                                             │
│  9.4 RESPONSE PARSING:                                                     │
│  ────────────────────────────────────────────────────────────────────────  │
│  • Extract: content from choices[0].message.content                        │
│  • Extract: usage (prompt_tokens, completion_tokens, total_tokens)         │
│  • Calculate: ttft_ms (Time To First Token)                                │
│  • Return: {content, usage, model, id, ttft_ms}                            │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 10: ANSWER POST-PROCESSING                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py::query_rag()                                            │
│  ────────────────────────────────────────────────────────────────────────  │
│                                                                             │
│  10.1 MARKDOWN CLEANUP:                                                    │
│  ────────────────────────────────────────────────────────────────────────  │
│  • answer = clean_markdown_formatting(raw_content)                         │
│  • Converts: "- " → "• " (bullet points)                                   │
│  • Removes: markdown artifacts                                             │
│                                                                             │
│  10.2 FORMATTING NORMALIZATION:                                            │
│  ────────────────────────────────────────────────────────────────────────  │
│  • Replace: "\n- " → "\n• "                                                 │
│  • Normalize: blank lines between sections                                 │
│  • Remove: [SOURCE X], [Chunk X] citations                                │
│                                                                             │
│  10.3 KEYWORD HIGHLIGHTING (if important_words):                           │
│  ────────────────────────────────────────────────────────────────────────  │
│  • answer = highlight_answer_with_keywords(answer, important_words)        │
│  • Wraps: important words in <mark> tags                                   │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 11: PERSISTENCE & METRICS                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py::query_rag()                                            │
│  ────────────────────────────────────────────────────────────────────────  │
│                                                                             │
│  11.1 SAVE RESPONSE TO DB:                                                 │
│  ────────────────────────────────────────────────────────────────────────  │
│  response_create = schemas.ResponseCreate(                                 │
│      query_id=query_row.id,                                                │
│      response_text=answer,                                                  │
│      retrieved_context_ids=[c["id"] for c in chunks],                       │
│      llm_model=llm_model,                                                  │
│      latency_ms=latency_ms,                                                 │
│      prompt_tokens=prompt_tokens,                                           │
│      completion_tokens=completion_tokens,                                    │
│      total_tokens=total_tokens,                                             │
│      response_metadata={...}                                               │
│  )                                                                          │
│  crud.create_response(db, response_create)                                 │
│                                                                             │
│  11.2 RECORD MONITORING METRICS:                                           │
│  ────────────────────────────────────────────────────────────────────────  │
│  monitoring.record_request(                                                │
│      query_text=question,                                                   │
│      expanded_query=expanded_query,                                         │
│      chunks_retrieved=len(chunks),                                          │
│      llm_model=llm_model,                                                  │
│      prompt_tokens=prompt_tokens,                                           │
│      completion_tokens=completion_tokens,                                   │
│      latency_ms=latency_ms,                                                 │
│      ttft_ms=ttft_ms,                                                       │
│      success=True,                                                          │
│      session_id=session_id,                                                 │
│      response_text=answer,                                                  │
│      source_names=source_names                                              │
│  )                                                                          │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STEP 12: HTTP RESPONSE                                   │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  app/routes/chat.py::query_rag()                                            │
│  ────────────────────────────────────────────────────────────────────────  │
│  Return:                                                                    │
│  {                                                                          │
│      "question": "What is GST?",                                           │
│      "answer": "GST (Goods and Services Tax) is...",                        │
│      "reply": "GST (Goods and Services Tax) is...",  # Frontend alias     │
│      "important_words": ["GST", "tax", "compliance"]                       │
│  }                                                                          │
│                                                                             │
│  app/routes/chat.py::chat() (wrapper)                                      │
│  ────────────────────────────────────────────────────────────────────────  │
│  Return:                                                                    │
│  {                                                                          │
│      "status": "success",                                                  │
│      "answer": "...",                                                       │
│      "important_words": [...]                                               │
│  }                                                                          │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Detailed Component Breakdown

### 1. Entry Points

| Endpoint | Handler | File | Purpose |
|----------|---------|------|---------|
| `POST /chat` | `chat()` | `app/routes/chat.py:56` | Simple wrapper, delegates to `query_rag()` |
| `POST /api/user/chat` | `chat()` | `app/routes/chat.py:56` | Same as above (prefixed) |
| `POST /query` | `query_rag()` | `app/routes/chat.py:135` | Full RAG pipeline |

**Router Registration** (`app/main.py:247-248`):
```python
app.include_router(chat_routes.router, prefix="/api/user")
app.include_router(chat_routes.router)  # Root path
```

---

### 2. Query Expansion Service

**File**: `app/services/query_expansion_service.py`

**Strategies**:
- `static`: Pre-defined keyword expansion
- `llm`: LLM-based expansion
- `hybrid`: Combination of static + LLM
- `module_wise`: Domain-specific expansion
- `token_optimized`: Token-efficient expansion

**Flow**:
```
question → QueryExpansionService.expand() → {
    expanded_queries: List[str],
    important_words: List[str],
    strategy_used: str
}
```

**Singleton Pattern**:
```python
_expansion_service = None

def get_expansion_service() -> QueryExpansionService:
    global _expansion_service
    if _expansion_service is None:
        _expansion_service = QueryExpansionService()
    return _expansion_service
```

---

### 3. Hybrid Retrieval System

**File**: `app/hybrid_retrievel/hybrid_retrievel.py`

**Components**:
- **Dense Search**: `dense_search_pgvector()` - pgvector cosine similarity
- **Sparse Search**: `BM25SparseRetriever` - BM25 keyword matching
- **Hybrid Merge**: Weighted combination (default: 60% dense, 40% sparse)

**Flow**:
```
query_embedding ──┐
                  ├─→ hybrid_retrieve() ──→ Normalized + Merged Results
query (text) ─────┘
```

**Fallback Logic**:
- If `BM25_AVAILABLE=False` → Dense only
- If `sparse_retriever=None` → Dense only
- If sparse search fails → Dense only

---

### 4. Reranking Service

**File**: `app/services/reranking_service.py`

**Available Rerankers**:
- **CrossEncoder**: Local BERT-based reranker
- **Cohere**: Cohere API reranker
- **BGE**: BAAI General Embedding reranker
- **LLM**: LLM-based reranking

**Flow**:
```
chunks (30) → rerank_chunks() → Top-k chunks (5) sorted by relevance
```

---

### 5. Prompt Template System

**File**: `app/services/prompt_templates.py`

**Template Library**: `PROMPT_LIBRARY` dictionary

**Key Template**: `"rag"` (ID: "rag")
- Includes: System role, KB context, user question, formatting instructions
- Parameters: `{retrieved_context}`, `{user_query}`

**Function**: `build_prompt_from_template(template_id, params)`
- Looks up template by ID
- Substitutes parameters
- Returns formatted prompt string

---

### 6. LLM Integration (OpenRouter)

**File**: `app/services/openrouter.py`

**Function**: `call_openrouter_chat(prompt_text, api_key, model, timeout)`

**Features**:
- Prompt parsing (SYSTEM ROLE extraction)
- Language detection (Tamil support)
- Token tracking
- TTFT (Time To First Token) measurement
- Error handling (timeout, network, API errors)

**API Endpoint**: `https://openrouter.ai/api/v1/chat/completions`

**Default Model**: `mistralai/mistral-7b-instruct`

---

### 7. Database Schema

**Tables**:
- `user_queries`: Stores user questions
- `query_responses`: Stores LLM responses
- `document_chunks`: Knowledge base chunks with embeddings
- `sessions`: Session tracking

**CRUD Functions** (`app/crud.py`):
- `create_query()`: Save user query
- `create_response()`: Save LLM response

---

## Data Flow Diagrams

### Complete Data Transformation Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│ INPUT: User Question                                                     │
│ "What is GST?"                                                           │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 1: Normalization                                                    │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  { "question": "What is GST?" }                                   │
│ Output: question = "What is GST?"                                        │
│         session_id = "03022026-abc12345"                                 │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 2: Query Expansion                                                  │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  "What is GST?"                                                   │
│ Output: expanded_query = "What is GST? Goods and Services Tax..."      │
│         important_words = ["GST", "tax", "compliance"]                  │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 3: Embedding Generation                                             │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  "What is GST? Goods and Services Tax..."                        │
│ Model:  SentenceTransformer("all-MiniLM-L6-v2")                        │
│ Output: query_embedding = [0.123, -0.456, 0.789, ...] (384 dims)        │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 4: Retrieval                                                        │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  query_embedding, expanded_query                                 │
│ Method: Hybrid (Dense + Sparse) or Dense-only                            │
│ Output: chunks = [                                                       │
│   {                                                                      │
│     "id": 123,                                                           │
│     "text": "GST is a comprehensive indirect tax...",                     │
│     "content": "GST is a comprehensive indirect tax...",                │
│     "metadata": {"source": "gst_guide.pdf", "doc_type": "GST"},         │
│     "score": 0.85                                                        │
│   },                                                                     │
│   ... (30 chunks if reranking, else 5)                                   │
│ ]                                                                        │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 5: Content Preparation                                              │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  chunks (30)                                                      │
│ Process: Merge → Rerank → Trim                                           │
│ Output: chunks (5) - Top-k reranked chunks                               │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 6: Context Building                                                 │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  chunks (5)                                                       │
│ Process: Format with source headers, truncate if needed                  │
│ Output: context = """                                                   │
│   [Source: gst_guide.pdf] [ID: 123] [Type: GST]                        │
│   GST is a comprehensive indirect tax...                                 │
│                                                                          │
│   [Source: tax_manual.pdf] [ID: 456] [Type: Tax]                        │
│   The Goods and Services Tax Act...                                      │
│   """                                                                    │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 7: Prompt Construction                                              │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  context, question                                                │
│ Template: "rag"                                                          │
│ Output: prompt = """                                                     │
│   You are a senior Indian Tax, GST, and Compliance Advisor.              │
│                                                                          │
│   KNOWLEDGE BASE CONTEXT:                                                │
│   [Source: gst_guide.pdf] [ID: 123]                                     │
│   GST is a comprehensive indirect tax...                                │
│   ...                                                                    │
│                                                                          │
│   USER QUESTION:                                                         │
│   What is GST?                                                           │
│                                                                          │
│   ... [formatting instructions] ...                                      │
│   """                                                                    │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 8: LLM Call                                                         │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  prompt                                                            │
│ API:    OpenRouter /chat/completions                                     │
│ Model:  mistralai/mistral-7b-instruct                                    │
│ Output: {                                                                │
│   "content": "GST (Goods and Services Tax) is a comprehensive...",       │
│   "usage": {                                                             │
│     "prompt_tokens": 1250,                                               │
│     "completion_tokens": 450,                                            │
│     "total_tokens": 1700                                                 │
│   },                                                                     │
│   "model": "mistralai/mistral-7b-instruct",                              │
│   "ttft_ms": 120                                                         │
│ }                                                                        │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 9: Post-Processing                                                 │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  raw_content = "GST (Goods and Services Tax) is..."              │
│ Process:                                                                 │
│   1. clean_markdown_formatting() - Remove markdown artifacts             │
│   2. Format normalization - Bullet points, spacing                     │
│   3. Citation cleanup - Remove [SOURCE X]                               │
│   4. Keyword highlighting - Wrap important_words in <mark>              │
│ Output: answer = "GST (<mark>Goods and Services Tax</mark>) is..."     │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 10: Persistence                                                      │
│ ──────────────────────────────────────────────────────────────────────  │
│ Input:  answer, chunks, metrics                                          │
│ Process:                                                                 │
│   1. Save to query_responses table                                       │
│   2. Record monitoring metrics                                           │
│ Output: Response saved, metrics logged                                    │
└────────────────────────────┬────────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ OUTPUT: HTTP Response                                                    │
│ {                                                                        │
│   "question": "What is GST?",                                           │
│   "answer": "GST (Goods and Services Tax) is...",                        │
│   "reply": "GST (Goods and Services Tax) is...",                         │
│   "important_words": ["GST", "tax", "compliance"]                       │
│ }                                                                        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Error Handling & Fallbacks

### Error Handling Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    ERROR HANDLING STRATEGY                             │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 1. Query Expansion Failure                                             │
│ ──────────────────────────────────────────────────────────────────────  │
│ Error:  ImportError, Exception in expansion_service.expand()           │
│ Action: expanded_query = question (use original)                       │
│ Log:    logger.warning("Query expansion failed: {e}")                 │
│ Result: Pipeline continues with original question                       │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 2. Embedding Generation Failure                                        │
│ ──────────────────────────────────────────────────────────────────────  │
│ Error:  Exception in embedding_model.encode()                          │
│ Action: Raise HTTPException(status_code=500)                           │
│ Log:    logger.error("Embedding failed: {e}")                         │
│ Result: Request fails, error returned to client                         │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 3. Hybrid Retrieval Failure                                            │
│ ──────────────────────────────────────────────────────────────────────  │
│ Error:  ImportError, Exception in hybrid_retrieve()                   │
│ Action: Fallback to semantic_search() (dense-only)                    │
│ Log:    logger.warning("Hybrid retrieval failed: {e}")                 │
│ Result: Pipeline continues with dense search                            │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 4. Sparse Retriever Initialization Failure                            │
│ ──────────────────────────────────────────────────────────────────────  │
│ Error:  BM25_AVAILABLE=False, Exception in BM25SparseRetriever()       │
│ Action: sparse_retriever = None, use dense-only                       │
│ Log:    logger.warning("Sparse retriever init failed: {e}")           │
│ Result: Hybrid falls back to dense-only                                 │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 5. Reranking Failure                                                    │
│ ──────────────────────────────────────────────────────────────────────  │
│ Error:  Exception in rerank_chunks()                                  │
│ Action: chunks = chunks[:top_k] (use original order)                    │
│ Log:    logger.warning("Reranking failed: {e}")                       │
│ Result: Pipeline continues without reranking                            │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 6. LLM API Failure                                                      │
│ ──────────────────────────────────────────────────────────────────────  │
│ Error:  HTTPException, Timeout, NetworkError                          │
│ Action: Raise HTTPException with appropriate status code               │
│ Log:    logger.error("LLM call failed: {e}")                           │
│ Result: Request fails, error returned to client                         │
│                                                                         │
│ Note: If Mistral is disabled (monitoring.model_settings),               │
│       answer = f"Based on knowledge base documents:\n{context[:2000]}" │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ 7. Database Save Failure                                                │
│ ──────────────────────────────────────────────────────────────────────  │
│ Error:  Exception in crud.create_response()                           │
│ Action: db.rollback(), log error, continue                            │
│ Log:    logger.error("Failed to save response: {e}")                  │
│ Result: Response still returned to client (DB save is non-critical)     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Performance Metrics

### Tracked Metrics

| Metric | Source | Location | Description |
|--------|--------|----------|-------------|
| `latency_ms` | `time.time()` | `app/routes/chat.py` | Total request latency |
| `ttft_ms` | OpenRouter API | `app/services/openrouter.py` | Time To First Token |
| `prompt_tokens` | OpenRouter API | `app/services/openrouter.py` | Input tokens |
| `completion_tokens` | OpenRouter API | `app/services/openrouter.py` | Output tokens |
| `total_tokens` | OpenRouter API | `app/services/openrouter.py` | Total tokens |
| `chunks_retrieved` | Pipeline | `app/routes/chat.py` | Number of KB chunks |
| `chunks_reranked` | Pipeline | `app/routes/chat.py` | Number after reranking |
| `source_names` | Pipeline | `app/routes/chat.py` | KB source files used |

### Monitoring Service

**File**: `app/services/monitoring.py`

**Function**: `monitoring.record_request(...)`

**Stored Data**:
- Query text, expanded query
- Chunks retrieved, reranked
- LLM model, tokens, latency
- Session ID, source names
- Success/failure status

---

## Key File Reference Map

| File | Key Functions/Classes | Purpose |
|------|----------------------|---------|
| `app/main.py` | `app`, router registration | FastAPI app initialization |
| `app/routes/chat.py` | `chat()`, `query_rag()`, `rerank_chunks()` | Main RAG pipeline orchestration |
| `app/schemas.py` | `QueryCreate`, `ResponseCreate` | Request/response models |
| `app/crud.py` | `create_query()`, `create_response()` | Database persistence |
| `app/vector_search.py` | `semantic_search()` | Dense vector search (pgvector) |
| `app/hybrid_retrievel/hybrid_retrievel.py` | `hybrid_retrieve()`, `BM25SparseRetriever` | Hybrid retrieval (dense + sparse) |
| `app/services/query_expansion_service.py` | `QueryExpansionService.expand()` | Query expansion strategies |
| `app/services/reranking_service.py` | `RerankingService.rerank()` | Chunk reranking |
| `app/services/prompt_templates.py` | `build_prompt_from_template()` | Prompt template system |
| `app/services/openrouter.py` | `call_openrouter_chat()` | LLM API integration |
| `app/services/llm_service.py` | `clean_markdown_formatting()`, `highlight_answer_with_keywords()` | Answer post-processing |
| `app/services/monitoring.py` | `monitoring.record_request()` | Metrics tracking |

---

## Summary

This RAG pipeline implements a **production-ready question-answering system** with:

✅ **Hybrid Retrieval**: Dense (pgvector) + Sparse (BM25)  
✅ **Query Expansion**: Multiple strategies (static, LLM, hybrid)  
✅ **Reranking**: Multiple rerankers (CrossEncoder, Cohere, BGE, LLM)  
✅ **Robust Error Handling**: Graceful fallbacks at every stage  
✅ **Performance Tracking**: Comprehensive metrics and monitoring  
✅ **Multi-language Support**: Tamil detection and handling  
✅ **Template System**: Flexible prompt templates  
✅ **Database Persistence**: Query and response logging  

The system is designed to be **resilient**, **scalable**, and **maintainable** with clear separation of concerns and comprehensive error handling.
