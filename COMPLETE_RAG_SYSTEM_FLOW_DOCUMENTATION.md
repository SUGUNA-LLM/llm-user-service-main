# Complete RAG System Flow Documentation
## End-to-End Process: User Question to Answer Generation

---

## Table of Contents
1. [Overview](#overview)
2. [Frontend Flow](#frontend-flow)
3. [Backend API Endpoints](#backend-api-endpoints)
4. [Complete Request Flow](#complete-request-flow)
5. [Database Operations](#database-operations)
6. [Detailed Function Explanations](#detailed-function-explanations)
7. [API Endpoint Reference](#api-endpoint-reference)

---

## Overview

This document provides a comprehensive, line-by-line explanation of the entire RAG (Retrieval-Augmented Generation) system flow, from when a user asks a question in the frontend to when they receive an answer. The system integrates:

- **Frontend**: HTML/JavaScript chat interface
- **Backend**: FastAPI Python application
- **Database**: PostgreSQL with pgvector extension
- **LLM**: OpenRouter API (Mistral model)
- **RAG Pipeline**: Query Expansion → Hybrid Retrieval → Reranking → Prompt Template → LLM Generation

---

## Frontend Flow

### File: `app/templates/index.html`

#### 1. User Input Handling (Lines 734-798)

**Location**: JavaScript `sendMessage()` function

**Flow**:
```javascript
// Line 734: Function triggered when user clicks "Send" or presses Enter
async function sendMessage() {
    // Line 735: Get user question from textarea
    const question = chatInput.value.trim();
    
    // Line 736: Get selected files (if any)
    const files = [...selectedFiles];
    
    // Lines 738-740: Validation - ensure question or files exist
    if (!question && files.length === 0) {
        return;
    }
    
    // Line 743: Display user message in chat UI
    addMessage('user', question, files);
    
    // Lines 746-749: Clear input and reset UI
    chatInput.value = '';
    chatInput.style.height = 'auto';
    selectedFiles = [];
    updateFilePreview();
    
    // Lines 752-754: Disable send button during request
    const sendBtn = document.getElementById('sendBtn');
    sendBtn.disabled = true;
    sendBtn.textContent = 'Sending...';
    
    // Line 757: Show loading indicator
    showLoading();
    
    // Lines 759-797: Make API call to backend
    try {
        // Line 763: POST request to /chat endpoint
        const response = await fetch('/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ question })
        });
        
        // Lines 771-778: Parse JSON response
        const text = await response.text();
        let data;
        try {
            data = JSON.parse(text);
        } catch (parseError) {
            throw new Error("Server returned invalid JSON");
        }
        
        // Line 780: Remove loading indicator
        removeLoading();
        
        // Lines 782-785: Handle error responses
        if (data.status === "error") {
            addMessage('assistant', `Error: ${data.message}`);
            return;
        }
        
        // Lines 788-789: Display assistant answer
        const answerText = data.answer || data.reply || 'No answer provided';
        addMessage('assistant', answerText);
        
    } catch (error) {
        // Lines 791-793: Handle network/parsing errors
        removeLoading();
        addMessage('assistant', `Error: ${error.message || 'Failed to get response'}`);
    } finally {
        // Lines 794-797: Re-enable send button
        sendBtn.disabled = false;
        sendBtn.textContent = 'Send';
    }
}
```

**Key Points**:
- User question is sent as JSON: `{ "question": "What is GST?" }`
- Request goes to `/chat` endpoint (POST)
- Response contains `answer` or `reply` field
- UI updates in real-time with loading states

---

## Backend API Endpoints

### Entry Point: `/chat` Endpoint

**File**: `app/routes/chat.py`  
**Function**: `chat()` (Lines 60-147)  
**Method**: POST  
**Route**: `/chat`

---

## Complete Request Flow

### Step 1: Request Reception

**File**: `app/routes/chat.py`  
**Function**: `chat()` (Lines 60-147)

```python
# Line 60: FastAPI route decorator - handles POST requests to /chat
@router.post("/chat")
async def chat(
    payload: dict,                    # Line 62: Request body as dictionary
    db: Session = Depends(get_db),     # Line 63: Database session dependency
    reranking_enabled: bool = Query(True),  # Line 64: Query parameter
    reranker_type: str = Query(None),   # Line 65: Optional reranker type
    limit: int = Query(5),             # Line 66: Number of chunks to retrieve
    hybrid_retrieval_enabled: bool = Query(False),  # Line 67: Enable hybrid search
):
```

**What Happens**:
1. **Line 77**: Start timing for latency measurement
2. **Line 80**: Extract question from payload (`question` or `query_text`)
3. **Lines 81-82**: Validate question exists, raise HTTPException if missing
4. **Line 84**: Log incoming request
5. **Lines 87-93**: Generate or use session_id from payload
6. **Lines 95-101**: Create `QueryCreate` schema object
7. **Lines 102-110**: Call `query_rag()` function (main RAG pipeline)

---

### Step 2: RAG Pipeline Entry

**File**: `app/routes/chat.py`  
**Function**: `query_rag()` (Lines 150-825)

This is the **core RAG pipeline function** that orchestrates the entire process.

#### 2.1 User Query Processing (Lines 171-193)

```python
# Line 171: Start timing for performance tracking
start_time = time.time()

# Line 173: Extract question text from payload
question = payload.get_question_text()

# Lines 174-175: Validate question exists
if not question:
    raise HTTPException(status_code=400, detail="Missing 'question' or 'query_text' field")

# Lines 179-182: Generate session_id if not provided
if not payload.session_id:
    date_str = datetime.now().strftime("%d%m%Y")
    short_uuid = str(uuid.uuid4())[:8]
    payload.session_id = f"{date_str}-{short_uuid}"

# Line 185: Save query to database
query_row = crud.create_query(db, payload)

# Lines 188-193: Track session activity
if payload.session_id:
    from app.services.session_service import track_session
    try:
        track_session(db, payload.session_id)
    except Exception as e:
        logger.warning(f"Failed to track session in database: {e}")
```

**Database Operation**: `crud.create_query()`
- **File**: `app/crud.py` (Lines 12-26)
- **Action**: Inserts new row into `user_queries` table
- **Fields Saved**: `query_text`, `user_id`, `session_id`, `is_temporary`, `language`, `created_at`

---

#### 2.2 Query Expansion (Lines 195-254)

**Purpose**: Enhance user query with related terms and important keywords

```python
# Line 196: Initialize expanded_query with original question
expanded_query = question
important_words = []
expansion_strategy_used = None

# Line 200: Check if query expansion is enabled
if query_expansion_enabled:
    try:
        # Lines 202-204: Import and get expansion service
        from app.services.query_expansion_service import get_expansion_service, parse_strategy
        expansion_service = get_expansion_service()
        
        # Lines 207-209: Determine expansion strategy
        default_strategy_env = os.getenv("QUERY_EXPANSION_STRATEGY", "hybrid")
        strategy_input = expansion_strategy if expansion_strategy else default_strategy_env
        strategy_enum = parse_strategy(strategy_input)
        
        # Line 211: Log strategy being used
        logger.info(f"🔄 Expanding query using strategy: {strategy_enum}")
        
        # Lines 214-219: Perform expansion
        expansion_result = expansion_service.expand(
            query=question,
            strategy=strategy_enum,
            max_tokens=200,
            use_important_words=True
        )
        
        # Lines 222-232: Extract expanded query
        expanded_queries = expansion_result.get("expanded_queries", [question])
        if expanded_queries:
            first = expanded_queries[0]
            expanded_query = first if isinstance(first, str) else str(first)
            if not (expanded_query and expanded_query.strip()):
                expanded_query = question
            logger.info(f"✅ Query expanded: {question[:50]}... -> {expanded_query[:50]}...")
        else:
            expanded_query = question
        
        # Lines 234-237: Extract important words for highlighting
        important_words = expansion_result.get("important_words", [])
        important_words = [w for w in important_words if isinstance(w, str) and w.strip()]
        expansion_strategy_used = expansion_result.get("strategy_used", "unknown")
        
        # Line 241: Log important words count
        if important_words:
            logger.info(f"✅ Extracted {len(important_words)} important words for highlighting")
            
    except ImportError as e:
        # Line 248: Fallback if expansion service unavailable
        logger.warning(f"⚠️ Query expansion service not available: {e}")
        expanded_query = question
    except Exception as e:
        # Lines 250-252: Fallback on expansion failure
        logger.error(f"❌ Query expansion failed: {e}", exc_info=True)
        expanded_query = question
else:
    # Line 254: Expansion disabled
    logger.debug("Query expansion disabled")
```

**Query Expansion Service**:
- **File**: `app/services/query_expansion_service.py`
- **Strategies Available**: `static`, `llm`, `hybrid`, `module_wise`, `token_optimized`
- **Output**: 
  - `expanded_queries`: List of enhanced queries
  - `important_words`: Keywords for answer highlighting
  - `strategy_used`: Which strategy was applied

**Example**:
- **Input**: "What is GST?"
- **Output**: 
  - Expanded: "What is Goods and Services Tax GST rate registration compliance?"
  - Important words: ["GST", "Goods and Services Tax", "rate", "registration"]

---

#### 2.3 Query Embedding Generation (Lines 256-282)

**Purpose**: Convert text query to vector embedding for semantic search

```python
# Lines 258-261: Generate embedding asynchronously
try:
    query_embedding = await asyncio.to_thread(
        embedding_model.encode, expanded_query
    )
    query_embedding = query_embedding.tolist()
```

**Embedding Model**:
- **Model**: `all-MiniLM-L6-v2` (SentenceTransformer)
- **Dimension**: 384
- **File**: `app/routes/chat.py` (Line 32)
- **Initialization**: `embedding_model = SentenceTransformer("all-MiniLM-L6-v2")`

**What Happens**:
1. **Line 258**: Run embedding generation in thread pool (non-blocking)
2. **Line 259**: Encode expanded query to 384-dimensional vector
3. **Line 260**: Convert numpy array to Python list
4. **Result**: `query_embedding` = `[0.123, -0.456, 0.789, ...]` (384 values)

**Error Handling** (Lines 262-282):
- If embedding fails, record error in monitoring
- Raise HTTPException with error details

---

#### 2.4 Database Retrieval (Lines 284-364)

**Purpose**: Search knowledge base for relevant document chunks

##### Option A: Hybrid Retrieval (Lines 290-336)

```python
# Line 290: Check if hybrid retrieval is enabled
if hybrid_retrieval_enabled:
    try:
        # Lines 293-297: Import hybrid retrieval functions
        from app.hybrid_retrievel import hybrid_retrieve, BM25SparseRetriever, load_documents_from_db
        
        # Line 297: Load ALL documents from database for BM25 index
        all_documents = load_documents_from_db(db)
        
        # Lines 300-308: Initialize sparse retriever (BM25)
        sparse_retriever = None
        if all_documents:
            try:
                sparse_retriever = BM25SparseRetriever(all_documents)
                logger.info(f"✅ Sparse retriever initialized with {len(all_documents)} documents")
            except Exception as e:
                logger.warning(f"⚠️ Sparse retriever initialization failed: {e}. Using dense only.")
        else:
            logger.warning("⚠️ No documents found in database for sparse retrieval. Using dense only.")
        
        # Lines 311-317: Perform hybrid retrieval
        hybrid_results = hybrid_retrieve(
            db=db,
            query=expanded_query,
            query_embedding=query_embedding,
            sparse_retriever=sparse_retriever,
            k=search_limit,
        )
        
        # Lines 320-328: Convert hybrid results to standard format
        chunks = []
        for result in hybrid_results:
            doc = result.get("doc", {})
            chunks.append({
                "id": doc.get("id"),
                "text": doc.get("content") or doc.get("text") or doc.get("chunk_text", ""),
                "content": doc.get("content") or doc.get("text") or doc.get("chunk_text", ""),
                "metadata": doc.get("metadata", {})
            })
        
        logger.info(f"✅ Hybrid retrieval returned {len(chunks)} chunks")
```

**Hybrid Retrieval Details**:
- **File**: `app/hybrid_retrievel/hybrid_retrievel.py`
- **Function**: `hybrid_retrieve()` (Lines 150-183)
- **Components**:
  1. **Dense Search**: Vector similarity using pgvector (60% weight)
  2. **Sparse Search**: BM25 keyword matching (40% weight)
- **Combination**: Normalized scores combined and sorted

**Dense Search Function**:
- **File**: `app/hybrid_retrievel/hybrid_retrievel.py` (Lines 110-144)
- **SQL Query**: Uses pgvector `<=>` operator for cosine similarity
- **Query**:
  ```sql
  SELECT id, chunk_text, metadata,
         1 - (embedding <=> (:emb)::vector) AS score
  FROM document_chunks
  WHERE embedding IS NOT NULL
  ORDER BY embedding <=> (:emb)::vector
  LIMIT :k
  ```

**Sparse Search (BM25)**:
- **File**: `app/hybrid_retrievel/hybrid_retrievel.py` (Lines 73-104)
- **Class**: `BM25SparseRetriever`
- **Method**: Tokenizes query and documents, calculates BM25 scores
- **Library**: `rank_bm25` package

##### Option B: Standard Dense Search (Lines 337-339)

```python
else:
    # Use standard dense search
    chunks = semantic_search(db, query_embedding, top_k=search_limit)
```

**Semantic Search Function**:
- **File**: `app/vector_search.py` (Lines 9-52)
- **Function**: `semantic_search()`
- **SQL Query**:
  ```sql
  SELECT id, chunk_text, metadata as chunk_metadata
  FROM document_chunks
  WHERE embedding IS NOT NULL
  ORDER BY embedding <=> (:query_embedding)::vector
  LIMIT :top_k
  ```
- **Returns**: List of chunks with `id`, `text`, `content`, `metadata`

**Database Table**: `document_chunks`
- **Columns**: `id`, `chunk_text`, `embedding` (Vector(384)), `metadata`, `source_name`, `file_path`
- **Index**: Vector similarity index on `embedding` column

---

#### 2.5 Content Preparation (Lines 372-442)

**Purpose**: Merge, rerank, and trim retrieved chunks

##### Step 5.1: Merge Chunks (Lines 375-402)

```python
# Line 373: Log content preparation start
logger.info(f"📦 Content Preparation: Starting with {len(chunks)} chunks from retrieval")

# Lines 376-397: Normalize chunk structure
merged_chunks = []
for i, chunk in enumerate(chunks):
    # Line 379: Try multiple field names for text content
    chunk_text = chunk.get("text") or chunk.get("content") or chunk.get("chunk_text") or ""
    
    # Lines 382-386: Handle nested structures (from hybrid retrieval)
    if not chunk_text or not chunk_text.strip():
        if "doc" in chunk:
            doc = chunk.get("doc", {})
            chunk_text = doc.get("text") or doc.get("content") or doc.get("chunk_text") or ""
    
    # Lines 389-397: Only add chunks with valid text
    if chunk_text and chunk_text.strip():
        normalized_chunk = {
            "id": chunk.get("id") or chunk.get("doc", {}).get("id"),
            "text": chunk_text,
            "content": chunk_text,
            "metadata": chunk.get("metadata") or chunk.get("doc", {}).get("metadata", {}),
            "score": chunk.get("score", chunk.get("final_score", 0.0))
        }
        merged_chunks.append(normalized_chunk)
    else:
        logger.warning(f"⚠️ Merge: Skipping chunk {i+1} - no text content found.")

# Line 401: Log merge results
logger.info(f"✅ Merge: {len(merged_chunks)} chunks after merging")
chunks = merged_chunks
```

**What Happens**:
- Normalizes different chunk formats to consistent structure
- Removes empty/invalid chunks
- Preserves scores and metadata

##### Step 5.2: Reranking (Lines 404-433)

```python
# Lines 405-408: Initialize reranking variables
chunks_reranked_count = 0
reranker_type_used = None
if not chunks:
    logger.error("❌ Content Preparation: No valid chunks after merge. Skipping reranking.")
elif reranking_enabled and chunks:
    try:
        # Lines 412-413: Get reranker type from query param or environment
        reranker_type_env = os.getenv("RERANKER_TYPE", "cross-encoder")
        reranker_type_to_use = reranker_type or reranker_type_env
        
        # Lines 415-418: Get reranking service
        reranking_service = get_reranking_service()
        available_types = reranking_service.get_available_types()
        
        logger.info(f"🔄 Reranking: Processing {len(chunks)} chunks using reranker type: {reranker_type_to_use}")
        
        # Line 420: Rerank chunks
        original_count = len(chunks)
        chunks = rerank_chunks(question, chunks, top_k=limit, reranker_type=reranker_type_to_use)
        chunks_reranked_count = len(chunks)
        reranker_type_used = reranker_type_to_use
        
        # Lines 424-428: Log reranking results
        if chunks_reranked_count > 0:
            logger.info(f"✅ Reranking: Reduced {original_count} chunks to {chunks_reranked_count} top results")
        else:
            logger.warning(f"⚠️ Reranking returned no chunks. Using original order.")
            chunks = chunks[:limit] if len(chunks) > 0 else []
    except Exception as e:
        logger.warning(f"⚠️ Reranking failed: {e}. Using original order.")
        chunks = chunks[:limit]
else:
    # Line 433: No reranking - just trim to limit
    chunks = chunks[:limit]
```

**Reranking Function**:
- **File**: `app/routes/chat.py` (Lines 37-57)
- **Function**: `rerank_chunks()`
- **Service**: `app/services/reranking_service.py`
- **Available Types**: `cross-encoder`, `cohere`, `bge`, `llm`

**Reranking Process**:
1. Takes original query and retrieved chunks
2. Scores each chunk's relevance to query
3. Sorts by relevance score
4. Returns top K chunks

##### Step 5.3: Trim (Lines 435-440)

```python
# Lines 436-438: Limit to final number of chunks
if chunks:
    chunks = chunks[:limit]
    logger.info(f"✅ Trim: Final {len(chunks)} chunks after trimming to limit={limit}")
else:
    logger.warning("⚠️ Trim: No chunks to trim")
```

**Purpose**: Ensure final chunk count matches `limit` parameter (default: 5)

---

#### 2.6 Context Building (Lines 444-524)

**Purpose**: Merge chunks into single context string for LLM prompt

```python
# Line 446: Log context building start
logger.info(f"🔨 Building context from {len(chunks)} chunks")

# Lines 448-449: Set limits to prevent token overflow
MAX_CONTEXT_CHARS = 8000
MAX_CHUNKS_FOR_CONTEXT = 5

context_parts = []
current_len = 0

# Lines 453-455: Handle empty chunks case
if not chunks:
    logger.warning("⚠️ No chunks retrieved. Knowledge base may be empty.")
    context = "No specific context available from knowledge base."
else:
    # Lines 463-464: Limit chunks to prevent token overflow
    chunks_to_use = chunks[:MAX_CHUNKS_FOR_CONTEXT] if len(chunks) > MAX_CHUNKS_FOR_CONTEXT else chunks
    if len(chunks) > MAX_CHUNKS_FOR_CONTEXT:
        logger.info(f"⚠️ Limiting context to {MAX_CHUNKS_FOR_CONTEXT} chunks")
    
    # Lines 467-511: Build context from chunks
    for i, c in enumerate(chunks_to_use):
        # Line 469: Get chunk text
        chunk_text = c.get('text') or c.get('content') or c.get('chunk_text') or ''
        
        # Lines 472-481: Handle empty chunks
        if not chunk_text or not chunk_text.strip():
            if '_rerank_metadata' in c:
                chunk_text = c.get('text') or c.get('content') or ''
            if not chunk_text or not chunk_text.strip():
                logger.warning(f"⚠️ Empty chunk {i+1} detected.")
                continue
        
        # Lines 484-487: Truncate long chunks
        MAX_CHUNK_CHARS = 1500
        if len(chunk_text) > MAX_CHUNK_CHARS:
            chunk_text = chunk_text[:MAX_CHUNK_CHARS] + "... [truncated]"
            logger.debug(f"⚠️ Truncated chunk {i+1} from {len(c.get('text', ''))} to {MAX_CHUNK_CHARS} chars")
        
        # Lines 490-502: Extract metadata
        metadata = c.get('metadata', {})
        if isinstance(metadata, dict):
            source = metadata.get('source') or metadata.get('source_name') or metadata.get('file_path') or 'unknown'
            doc_type = metadata.get('doc_type') or metadata.get('type') or metadata.get('category') or ''
        else:
            source = str(metadata) if metadata else 'unknown'
            doc_type = ''
        
        chunk_id = c.get('id', '')
        id_part = f" [ID: {chunk_id}]" if chunk_id else ""
        type_part = f" [{doc_type}]" if doc_type else ""
        
        # Line 503: Format chunk block
        block = f"[Source: {source}{id_part}{type_part}]\n{chunk_text}\n\n"
        
        # Lines 505-507: Check context length limit
        if current_len + len(block) > MAX_CONTEXT_CHARS:
            logger.info(f"⚠️ Reached MAX_CONTEXT_CHARS limit ({MAX_CONTEXT_CHARS}). Stopping context building.")
            break
        
        # Lines 509-511: Add block to context
        context_parts.append(block)
        current_len += len(block)
        logger.debug(f"✅ Added chunk {i+1} to context ({len(chunk_text)} chars)")
    
    # Line 513: Join all context parts
    context = "".join(context_parts)
    
    # Lines 516-522: Validate context is not empty
    if not context or not context.strip():
        logger.error(f"❌ Context is empty after processing {len(chunks)} chunks!")
        context = "No specific context available from knowledge base."
    else:
        logger.info(f"✅ Built context with {len(context_parts)} chunks ({len(context)} chars)")
```

**Context Format**:
```
[Source: GST_Act_2024.pdf [ID: 123] [GST]]
GST (Goods and Services Tax) is a comprehensive indirect tax...

[Source: Tax_Guide.pdf [ID: 456] [IT]]
Income Tax Act provisions...
```

**Limits**:
- Maximum context: 8000 characters
- Maximum chunks: 5 chunks
- Maximum per chunk: 1500 characters

---

#### 2.7 Prompt Template Selection (Lines 526-558)

**Purpose**: Auto-detect appropriate prompt template based on question type

```python
# Line 527: Log prompt creation
logger.info(f"📝 Creating prompt (context length: {len(context)} chars)")

# Line 530: AUTO TEMPLATE DETECTION
template_id, extra_params = detect_template_from_question(question)
logger.info(f"🧠 Prompt Template Selected: {template_id}")

# Lines 534-537: Debug logging for computation template
if template_id == "computation":
    logger.info(f"🔍 [COMPUTATION DEBUG] Template detected: {template_id}")
    logger.info(f"🔍 [COMPUTATION DEBUG] Extra params: {extra_params}")
    logger.info(f"🔍 [COMPUTATION DEBUG] Question: {question[:100]}")

# Lines 539-543: Build template parameters
params = {
    "retrieved_context": context,
    "user_query": question,
    **extra_params
}

# Lines 553-554: Add template IDs note for RAG template
if template_id == "rag":
    params["template_ids_note"] = get_rag_template_ids_note()

# Lines 557-558: BUILD PROMPT DYNAMICALLY
prompt = build_prompt_from_template(template_id=template_id, params=params)
logger.info(f"📋 Prompt built using template: {template_id}")
```

**Template Detection Function**:
- **File**: `app/services/prompt_templates.py` (Lines 872-1012)
- **Function**: `detect_template_from_question()`

**Template Detection Logic**:
1. **Comparison** (Lines 884-886): "difference between", "compare", "vs" → `comparison`
2. **Computation** (Lines 889-930): "calculate", "how much", numbers + tax terms → `computation`
3. **Definition** (Lines 932-942): "what is", "define" → `definition`
4. **Section Reference** (Lines 944-948): "section 80" → `section_reference`
5. **Procedure** (Lines 950-956): "how to", "procedure" → `procedure`
6. **GST Process** (Lines 958-961): "gst filing", "gstr" → `gst_process`
7. **Error Help** (Lines 963-965): "error", "invalid" → `error_help`
8. **Default**: `rag` template

**Prompt Building Function**:
- **File**: `app/services/prompt_templates.py` (Lines 1028-1048)
- **Function**: `build_prompt_from_template()`
- **Process**:
  1. Find template in `PROMPT_LIBRARY`
  2. Merge default params with provided params
  3. Format template string with params
  4. Return final prompt

**Example Prompt (RAG Template)**:
```
You are a senior Indian Tax, GST, and Compliance Advisor.

KNOWLEDGE BASE CONTEXT:
[Source: GST_Act.pdf]
GST is a comprehensive indirect tax...

USER QUESTION:
What is GST?

STRICT OUTPUT RULES (MUST FOLLOW EXACTLY):
1. Start with the word **Answer:** on its own line.
2. Next line: a short paragraph summarizing the answer.
3. Then create numbered sections...
```

---

#### 2.8 LLM Model Call (Lines 576-684)

**Purpose**: Send prompt to LLM and generate answer

```python
# Line 577: Log LLM call start
logger.info(f"🤖 Generated Answer: Processing with KB Data + LLM Mistral")

# Lines 578-580: Initialize variables
answer = ""
llm_model = None
llm_result = None

# Lines 583-586: Check if Mistral is enabled
with monitoring.lock:
    mistral_enabled = monitoring.model_settings.get("mistral_enabled", True)

logger.info(f"🔍 Mistral enabled status: {mistral_enabled}")

# Lines 588-591: Fallback if LLM disabled
if not mistral_enabled:
    logger.warning("⚠️ Mistral model is disabled. Using KB data only.")
    answer = f"Based on knowledge base documents:\n{context[:2000]}"
else:
    try:
        # Lines 594-595: Get API key and model from environment
        api_key = os.getenv("OPENROUTER_API_KEY")
        model = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
        
        if api_key:
            logger.info(f"🔑 Using LLM model: {model}")
            logger.info(f"📊 Input: KB Data ({len(context)} chars) + User Query + Prompt Template")
            
            try:
                # Line 602: Call LLM with constructed prompt
                llm_response = call_openrouter_chat(prompt, api_key, model)
                
                # Line 604: Store LLM result
                llm_result = llm_response
                
                # Line 605: Extract raw content
                raw_content = llm_response.get("content") or ""
                
                # Lines 617-620: Log source information
                logger.info("📚 SOURCES USED FOR THIS ANSWER:")
                for i, c in enumerate(chunks, start=1):
                    source = c.get('metadata', {}).get('source') or 'Unknown'
                    logger.info(f"   [SOURCE {i}] {source}")
                
                # Lines 623-631: Answer cleanup
                try:
                    answer = clean_markdown_formatting(raw_content)
                except Exception as e:
                    logger.warning(f"⚠️ clean_markdown_formatting failed: {e}. Using raw content.")
                    answer = raw_content
                
                # Lines 633-656: Format answer for UI
                # Force bullet style
                answer = answer.replace("\n- ", "\n• ")
                
                # Normalize spacing
                import re
                answer = re.sub(r'^(Answer:\s*)+', 'Answer:\n\n', answer, flags=re.IGNORECASE)
                answer = answer.replace(' --- ', '\n\n')
                answer = re.sub(r'^(\d+\.\s+.+)\n(• )', r'\1\n\n\2', answer, flags=re.MULTILINE)
                answer = re.sub(r'(• [^\n]+)\n(\d+\.\s+)', r'\1\n\n\2', answer, flags=re.MULTILINE)
                
                # Remove citations
                answer = re.sub(r'\[SOURCE\s+\d+\]', '', answer)
                answer = re.sub(r'\[Chunk\s+\d+\]', '', answer)
                answer = re.sub(r'\[Source\s+\d+\]', '', answer, flags=re.IGNORECASE)
                
                # Collapse spaces
                answer = re.sub(r'[ \t]+', ' ', answer)
                answer = answer.strip()
                
                # Lines 658-663: Highlight important words
                if important_words:
                    try:
                        from app.services.llm_service import highlight_answer_with_keywords
                        answer = highlight_answer_with_keywords(answer, important_words)
                    except Exception as e:
                        logger.warning(f"⚠️ highlight_answer_with_keywords failed: {e}")
                
                # Lines 665-670: Extract token counts and log success
                llm_model = llm_response.get("model", model)
                kb_chars = len(context)
                llm_chars = len(answer)
                total_chars = kb_chars + llm_chars
                logger.info(f"✅ Generated Answer: LLM response received ({llm_chars} chars) from {llm_model}")
                logger.info(f"📊 Output: KB response ({kb_chars} chars), LLM response ({llm_chars} chars), total ({total_chars} chars)")
                
            except HTTPException as http_err:
                logger.error(f"❌ LLM HTTP error: {http_err.detail}")
                raise http_err
        else:
            # Lines 675-677: Fallback if API key missing
            answer = f"Based on knowledge base documents:\n{context[:2000]}"
            logger.warning("⚠️ OPENROUTER_API_KEY not set. Using KB data only.")
    except HTTPException:
        raise
    except Exception as e:
        # Lines 680-683: Fallback on LLM error
        logger.error(f"❌ LLM call failed: {e}", exc_info=True)
        answer = f"Based on knowledge base documents:\n{context[:2000]}"
```

**LLM Call Function**:
- **File**: `app/services/openrouter.py` (Lines 21-303)
- **Function**: `call_openrouter_chat()`

**LLM Call Process** (Lines 21-303 in `openrouter.py`):

1. **Lines 23-31**: Validate API key
2. **Lines 33-38**: Set request headers
3. **Lines 40-110**: Parse prompt to extract system/user messages
   - If prompt has "SYSTEM ROLE:" section, extract it
   - Extract "CONTEXT" section (KB data)
   - Extract "USER QUESTION" section
   - Combine CONTEXT + USER QUESTION for user message
4. **Lines 112-133**: Add system message if needed
5. **Lines 146-147**: Add user message
6. **Lines 149-157**: Prepare request data
   - Model: `mistralai/mistral-7b-instruct`
   - Temperature: 0.3
   - Max tokens: 2000-2500
7. **Lines 164-240**: Retry logic (5 attempts with exponential backoff)
   - Retry on: 429, 500, 502, 503, 504
   - Delay: 2s → 4s → 8s → 15s (max)
8. **Lines 255-303**: Process response
   - Extract content from `choices[0].message.content`
   - Extract usage tokens
   - Calculate TTFT (Time To First Token)
   - Return: `{content, usage, model, id, ttft_ms}`

**API Endpoint**: `https://openrouter.ai/api/v1/chat/completions`

**Request Format**:
```json
{
  "model": "mistralai/mistral-7b-instruct",
  "messages": [
    {
      "role": "system",
      "content": "You are a professional tax assistant..."
    },
    {
      "role": "user",
      "content": "[CONTEXT]\n...\n\n[USER QUESTION]\nWhat is GST?"
    }
  ],
  "temperature": 0.3,
  "max_tokens": 2000
}
```

**Response Format**:
```json
{
  "choices": [{
    "message": {
      "content": "Answer:\n\nGST (Goods and Services Tax) is..."
    }
  }],
  "usage": {
    "prompt_tokens": 1500,
    "completion_tokens": 800,
    "total_tokens": 2300
  },
  "model": "mistralai/mistral-7b-instruct",
  "id": "chatcmpl-xxx"
}
```

---

#### 2.9 Response Saving (Lines 687-789)

**Purpose**: Save response to database and create chat message

```python
# Line 688: Calculate latency
latency_ms = int((time.time() - start_time) * 1000)

# Lines 691-695: Extract source names from chunks
source_names = []
for c in chunks:
    source = c.get('metadata', {}).get('source', '') or c.get('source_name', '')
    if source and source not in source_names:
        source_names.append(source)

# Lines 698-709: Get token counts from LLM result
prompt_tokens = 0
completion_tokens = 0
total_tokens = 0
ttft_ms = None
if llm_result and isinstance(llm_result, dict):
    usage = llm_result.get("usage", {})
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        total_tokens = usage.get("total_tokens", 0) or (prompt_tokens + completion_tokens)
    ttft_ms = llm_result.get("ttft_ms")

# Lines 712-717: Auto-tag response
try:
    from app.services.tagging_service import tag_response as tagging_tag_response
    auto_tags = tagging_tag_response(answer, question, max_tags=5)
except Exception as e:
    logger.warning(f"⚠️ Auto-tagging failed: {e}")
    auto_tags = []

# Lines 720-727: Multi-language response
language_response = None
try:
    from app.services.multilang_service import build_language_response
    language_hint = getattr(payload, "language", None)
    language_response = build_language_response(answer, language_hint=language_hint, include_tamil=True)
except Exception as e:
    logger.warning(f"⚠️ Multilang failed: {e}")
    language_response = {"english": answer, "tamil": ""}

# Lines 730-737: Prepare response metadata
response_metadata = {
    "prompt_tokens": prompt_tokens,
    "completion_tokens": completion_tokens,
    "total_tokens": total_tokens,
    "ttft_ms": ttft_ms,
    "chunks_retrieved": len(chunks),
    "source_names": source_names
}

# Lines 739-751: Create response schema
response_create = schemas.ResponseCreate(
    query_id=query_row.id,
    response_text=answer,
    retrieved_context_ids=[c.get("id") for c in chunks if c.get("id")],
    llm_model=llm_model,
    latency_ms=latency_ms,
    prompt_tokens=prompt_tokens,
    completion_tokens=completion_tokens,
    total_tokens=total_tokens,
    response_metadata=response_metadata,
    tags=auto_tags,
    language_response=language_response,
)

# Lines 752-761: Save response to database
response_row = None
try:
    response_row = crud.create_response(db, response_create)
except Exception as e:
    logger.error(f"❌ Failed to save response to database: {e}", exc_info=True)
    try:
        db.rollback()
    except Exception:
        pass

# Lines 764-788: Create ChatMessage for favourite/feedback
message_id = None
if response_row and query_row:
    current_session_id = getattr(payload, "session_id", None) or getattr(query_row, "session_id", None)
    user_id = getattr(payload, "user_id", None) or ""
    if current_session_id:
        try:
            from app.services.session_service import get_or_create_session
            get_or_create_session(
                db,
                user_id=user_id or "anonymous",
                session_id=current_session_id,
                is_temporary=getattr(payload, "is_temporary", False) or False,
            )
            msg_data = schemas.ChatMessageCreate(
                session_id=current_session_id,
                query_id=query_row.id,
                response_id=response_row.id,
                is_favourite=False,
                tags=auto_tags if auto_tags else None,
                feedback=None,
            )
            chat_msg = crud.create_chat_message(db, msg_data)
            message_id = chat_msg.id
        except Exception as e:
            logger.warning(f"Failed to create ChatMessage for favourite/feedback: {e}")
```

**Database Operations**:

1. **Save Response** (`crud.create_response()`):
   - **File**: `app/crud.py` (Lines 57-77)
   - **Table**: `query_responses`
   - **Fields**: `query_id`, `response_text`, `retrieved_context_ids`, `llm_model`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `response_metadata`, `tags`, `language_response`

2. **Create Chat Message** (`crud.create_chat_message()`):
   - **File**: `app/crud.py` (Lines 146-158)
   - **Table**: `chat_messages`
   - **Fields**: `session_id`, `query_id`, `response_id`, `is_favourite`, `tags`, `feedback`

---

#### 2.10 Monitoring & Return (Lines 790-825)

**Purpose**: Record metrics and return response to frontend

```python
# Lines 791-812: Record monitoring metrics
try:
    current_session_id = getattr(query_row, "session_id", None) or getattr(payload, "session_id", None)
    
    monitoring.record_request(
        query_text=question,
        expanded_query=expanded_query if query_expansion_enabled and expanded_query != question else None,
        chunks_retrieved=len(chunks),
        chunks_reranked=len(chunks) if reranking_enabled else 0,
        llm_model=llm_model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        success=True,
        session_id=current_session_id,
        response_text=answer,
        source_names=source_names
    )
except Exception as e:
    logger.warning(f"Failed to record monitoring metrics: {e}")

# Lines 815-825: Return response
return {
    "question": question,
    "answer": answer,
    "reply": answer,  # Frontend expects 'reply' field
    "important_words": important_words,
    "language_response": language_response,
    "tags": auto_tags,
    "query_id": query_row.id,
    "response_id": response_row.id if response_row else None,
    "message_id": message_id,
}
```

**Monitoring Service**:
- **File**: `app/services/monitoring.py`
- **Function**: `monitoring.record_request()`
- **Purpose**: Track performance metrics, token usage, latency

**Response Format**:
```json
{
  "question": "What is GST?",
  "answer": "Answer:\n\nGST (Goods and Services Tax) is...",
  "reply": "Answer:\n\nGST (Goods and Services Tax) is...",
  "important_words": ["GST", "Goods and Services Tax"],
  "language_response": {
    "english": "Answer:\n\nGST...",
    "tamil": ""
  },
  "tags": ["GST", "Tax"],
  "query_id": 123,
  "response_id": 456,
  "message_id": 789
}
```

---

## Database Operations

### Tables Used

#### 1. `user_queries`
- **Purpose**: Store user questions
- **Columns**: `id`, `query_text`, `user_id`, `session_id`, `is_temporary`, `language`, `created_at`, `query_metadata`
- **Created By**: `crud.create_query()` (Line 185)

#### 2. `query_responses`
- **Purpose**: Store LLM-generated answers
- **Columns**: `id`, `query_id`, `response_text`, `retrieved_context_ids`, `llm_model`, `latency_ms`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `response_metadata`, `tags`, `language_response`, `created_at`
- **Created By**: `crud.create_response()` (Line 754)

#### 3. `document_chunks`
- **Purpose**: Store knowledge base chunks with embeddings
- **Columns**: `id`, `chunk_text`, `embedding` (Vector(384)), `source_name`, `file_path`, `page_number`, `chunk_index`, `section`, `file_type`, `folder_assignment`, `metadata`, `ingested_at`
- **Queried By**: `semantic_search()` or `hybrid_retrieve()`

#### 4. `chat_sessions`
- **Purpose**: Track chat sessions
- **Columns**: `id`, `user_id`, `session_id`, `is_temporary`, `created_at`, `updated_at`, `is_deleted`
- **Created By**: `session_service.get_or_create_session()`

#### 5. `chat_messages`
- **Purpose**: Link queries and responses in sessions
- **Columns**: `id`, `session_id`, `query_id`, `response_id`, `is_favourite`, `tags`, `feedback`, `created_at`
- **Created By**: `crud.create_chat_message()` (Line 785)

#### 6. `sessions`
- **Purpose**: Track session activity
- **Columns**: `id`, `session_id`, `created_at`, `last_activity_at`, `query_count`
- **Updated By**: `session_service.track_session()`

---

## Detailed Function Explanations

### 1. `crud.create_query()` - Save User Query

**File**: `app/crud.py` (Lines 12-26)

```python
def create_query(db: Session, query: schemas.QueryCreate):
    """Create a new user query."""
    # Line 14: Extract question text (supports both 'question' and 'query_text')
    query_text = query.get_question_text() if hasattr(query, "get_question_text") else (query.query_text or query.question or "")
    
    # Lines 15-22: Create UserQuery model instance
    db_query = models.UserQuery(
        query_text=query_text,
        user_id=query.user_id,
        session_id=query.session_id,
        is_temporary=query.is_temporary if query.is_temporary is not None else False,
        language=query.language,
        query_metadata=query.query_metadata,
    )
    
    # Lines 23-25: Add to session, commit, refresh
    db.add(db_query)
    db.commit()
    db.refresh(db_query)
    return db_query
```

**SQL Equivalent**:
```sql
INSERT INTO user_queries (query_text, user_id, session_id, is_temporary, language, query_metadata, created_at)
VALUES (:query_text, :user_id, :session_id, :is_temporary, :language, :query_metadata, NOW())
RETURNING *;
```

---

### 2. `semantic_search()` - Vector Similarity Search

**File**: `app/vector_search.py` (Lines 9-52)

```python
def semantic_search(
    db: Session,
    query_embedding: list,  # 384-dimensional vector
    top_k: int = 5
):
    """
    Semantic search using pgvector cosine similarity.
    Converts embedding list to PostgreSQL vector format.
    """
    # Line 19: Convert Python list to PostgreSQL vector string
    # Input: [0.123, -0.456, 0.789, ...]
    # Output: '[0.123,-0.456,0.789,...]'
    embedding_str = '[' + ','.join(str(float(x)) for x in query_embedding) + ']'
    
    # Lines 22-28: SQL query using pgvector cosine distance operator (<=>)
    sql = text("""
        SELECT id, chunk_text, metadata as chunk_metadata
        FROM document_chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> (:query_embedding)::vector
        LIMIT :top_k
    """)
    
    # Lines 31-37: Execute query with parameters
    try:
        rows = db.execute(
            sql,
            {
                "query_embedding": embedding_str,
                "top_k": top_k
            }
        ).fetchall()
    except Exception as e:
        logger.error(f"❌ Vector search error: {e}", exc_info=True)
        db.rollback()
        raise
    
    # Lines 44-52: Format results
    return [
        {
            "id": r.id,
            "text": r.chunk_text,
            "content": r.chunk_text,
            "metadata": r.chunk_metadata if r.chunk_metadata else {}
        }
        for r in rows
    ]
```

**How It Works**:
1. Converts query embedding to PostgreSQL vector format
2. Uses `<=>` operator (cosine distance) to find similar vectors
3. Orders by similarity (lowest distance = most similar)
4. Returns top K chunks

**Performance**: Uses vector index on `embedding` column for fast similarity search

---

### 3. `hybrid_retrieve()` - Dense + Sparse Retrieval

**File**: `app/hybrid_retrievel/hybrid_retrievel.py` (Lines 150-183)

```python
def hybrid_retrieve(
    db: Session,
    query: str,
    query_embedding: List[float],
    sparse_retriever: Optional[BM25SparseRetriever] = None,
    k: int = 5,
    weight_dense: float = 0.6,  # 60% weight for dense search
    weight_sparse: float = 0.4,  # 40% weight for sparse search
):
    # Line 159: Get dense results (vector similarity)
    dense = dense_search_pgvector(db, query_embedding, k * 2)
    
    # Lines 161-167: Get sparse results (BM25 keyword matching)
    sparse = []
    if sparse_retriever:
        try:
            sparse = sparse_retriever.search(query, k * 2)
            logger.info(f"🔍 Sparse search returned {len(sparse)}")
        except Exception as e:
            logger.warning(f"Sparse retrieval failed: {e}")
    
    # Lines 169-171: Fallback to dense-only if sparse fails
    if not sparse:
        logger.info("⚠️ Using dense-only fallback")
        return dense[:k]
    
    # Lines 173-174: Normalize scores (0-1 range)
    d_scores = _normalize([r["score"] for r in dense])
    s_scores = _normalize([r["score"] for r in sparse])
    
    # Lines 176-180: Combine results with weighted scores
    combined = []
    for i, r in enumerate(dense):
        combined.append({"doc": r["doc"], "score": d_scores[i] * weight_dense})
    for i, r in enumerate(sparse):
        combined.append({"doc": r["doc"], "score": s_scores[i] * weight_sparse})
    
    # Lines 182-183: Sort by combined score and return top K
    combined.sort(key=lambda x: x["score"], reverse=True)
    return combined[:k]
```

**Advantages**:
- **Dense Search**: Captures semantic meaning (synonyms, related concepts)
- **Sparse Search**: Captures exact keyword matches
- **Combined**: Best of both worlds

---

### 4. `detect_template_from_question()` - Auto Template Selection

**File**: `app/services/prompt_templates.py` (Lines 872-1012)

**Logic Flow**:

1. **Comparison Detection** (Lines 884-886):
   ```python
   if any(k in q for k in ("difference between", "compare", "vs")):
       option_a, option_b = _parse_comparison_options(question)
       return "comparison", {"option_a": option_a, "option_b": option_b}
   ```

2. **Computation Detection** (Lines 889-930):
   ```python
   computation_keywords = ("calculate", "how much", "gst on", "tax on", ...)
   has_numbers = bool(re.search(r'\d+', q))
   if keyword_match or (has_numbers and tax_terms):
       return "computation", {"financial_data": question}
   ```

3. **Definition Detection** (Lines 932-942):
   ```python
   if any(q.startswith(k) for k in ("what is ", "define ", "meaning of ")):
       term = extract_term(question)
       return "definition", {"term": term}
   ```

4. **Default**: Returns `"rag"` template

**Template Library**: 25+ templates in `PROMPT_LIBRARY` (Lines 72-834)

---

### 5. `call_openrouter_chat()` - LLM API Call

**File**: `app/services/openrouter.py` (Lines 21-303)

**Key Features**:

1. **Retry Logic** (Lines 164-240):
   - 5 attempts maximum
   - Exponential backoff: 2s → 4s → 8s → 15s
   - Retries on: 429, 500, 502, 503, 504

2. **Prompt Parsing** (Lines 49-110):
   - Extracts "SYSTEM ROLE:" section → system message
   - Extracts "CONTEXT:" section → user message (KB data)
   - Extracts "USER QUESTION:" section → user message

3. **Response Processing** (Lines 255-303):
   - Extracts content from `choices[0].message.content`
   - Calculates token usage
   - Measures TTFT (Time To First Token)

**Error Handling**:
- Network errors → retry
- API errors → retry if retryable, else raise
- Timeout → retry up to max attempts

---

## API Endpoint Reference

### 1. POST `/chat`

**Purpose**: Main chat endpoint (user-facing)

**Request**:
```json
{
  "question": "What is GST?",
  "session_id": "11022026-abc12345",  // Optional
  "user_id": "user123",                // Optional
  "is_temporary": false                 // Optional
}
```

**Query Parameters**:
- `reranking_enabled` (bool, default: true)
- `reranker_type` (str, optional: "cross-encoder", "cohere", "bge", "llm")
- `limit` (int, default: 5)
- `hybrid_retrieval_enabled` (bool, default: false)

**Response**:
```json
{
  "status": "success",
  "answer": "Answer:\n\nGST (Goods and Services Tax)...",
  "reply": "Answer:\n\nGST (Goods and Services Tax)...",
  "important_words": ["GST", "Goods and Services Tax"],
  "language_response": {
    "english": "...",
    "tamil": ""
  },
  "tags": ["GST", "Tax"],
  "query_id": 123,
  "response_id": 456,
  "message_id": 789,
  "session_id": "11022026-abc12345"
}
```

---

### 2. POST `/query`

**Purpose**: Full RAG pipeline endpoint (programmatic)

**Request**: Same as `/chat`

**Query Parameters**:
- `query_expansion_enabled` (bool, default: true)
- `expansion_strategy` (str, optional: "static", "llm", "hybrid", "module_wise", "token_optimized")
- `reranking_enabled` (bool, default: true)
- `reranker_type` (str, optional)
- `hybrid_retrieval_enabled` (bool, default: false)
- `limit` (int, default: 5)

**Response**: Same as `/chat`

---

### 3. GET `/health`

**Purpose**: Health check endpoint

**Response**:
```json
{
  "status": "healthy",
  "vectorstore_initialized": true,
  "database_connected": true,
  "query_expansion_available": true,
  "reranking_available": true,
  "llm_configured": true,
  "llm_available": true,
  "llm_model": "mistralai/mistral-7b-instruct"
}
```

---

## Summary Flow Diagram

```
┌─────────────────┐
│  User Types     │
│  Question in UI │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Frontend       │
│  sendMessage()  │
│  POST /chat     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Backend        │
│  chat()         │
│  query_rag()    │
└────────┬────────┘
         │
         ├─► Step 1: Save Query (DB)
         │
         ├─► Step 2: Query Expansion
         │   └─► expansion_service.expand()
         │
         ├─► Step 3: Generate Embedding
         │   └─► embedding_model.encode()
         │
         ├─► Step 4: Database Retrieval
         │   ├─► Hybrid: hybrid_retrieve()
         │   │   ├─► Dense: semantic_search()
         │   │   └─► Sparse: BM25SparseRetriever.search()
         │   └─► OR Dense: semantic_search()
         │
         ├─► Step 5: Content Preparation
         │   ├─► Merge chunks
         │   ├─► Rerank: rerank_chunks()
         │   └─► Trim to limit
         │
         ├─► Step 6: Build Context
         │   └─► Format chunks → context string
         │
         ├─► Step 7: Prompt Template
         │   ├─► detect_template_from_question()
         │   └─► build_prompt_from_template()
         │
         ├─► Step 8: LLM Call
         │   └─► call_openrouter_chat()
         │       └─► POST https://openrouter.ai/api/v1/chat/completions
         │
         ├─► Step 9: Save Response (DB)
         │   ├─► crud.create_response()
         │   └─► crud.create_chat_message()
         │
         └─► Step 10: Return Answer
             └─► JSON response to frontend
                 │
                 ▼
         ┌─────────────────┐
         │  Frontend       │
         │  Display Answer │
         └─────────────────┘
```

---

## Key Technologies

1. **Frontend**: HTML5, JavaScript (Vanilla), Fetch API
2. **Backend**: FastAPI (Python), SQLAlchemy ORM
3. **Database**: PostgreSQL with pgvector extension
4. **Embedding Model**: SentenceTransformer `all-MiniLM-L6-v2` (384 dimensions)
5. **LLM**: OpenRouter API → Mistral 7B Instruct
6. **Reranking**: Cross-encoder, Cohere, BGE, or LLM-based
7. **Hybrid Retrieval**: Dense (pgvector) + Sparse (BM25)

---

## Performance Metrics

- **Average Latency**: 2-5 seconds (depending on LLM response time)
- **Token Limits**: 
  - Prompt: ~2000 tokens
  - Completion: ~2000 tokens
  - Total: ~4000 tokens per request
- **Chunk Limits**:
  - Retrieved: 30 chunks (before reranking)
  - Reranked: 5 chunks (after reranking)
  - Context: Max 8000 characters, 5 chunks
- **Database**: Vector index for fast similarity search (<100ms)

---

## Error Handling

1. **Missing Question**: HTTP 400
2. **Embedding Failure**: HTTP 500, fallback to original query
3. **Retrieval Failure**: HTTP 500, empty chunks
4. **LLM Failure**: Fallback to KB-only answer
5. **Database Failure**: Rollback transaction, log error

---

## Conclusion

This RAG system provides a complete pipeline from user question to generated answer, integrating:

- **Query Enhancement**: Expansion with important keywords
- **Hybrid Retrieval**: Semantic + keyword matching
- **Intelligent Reranking**: Relevance scoring
- **Template Selection**: Auto-detection based on question type
- **LLM Generation**: Context-aware answer generation
- **Database Persistence**: Full audit trail of queries and responses

The system is designed for scalability, reliability, and performance, with comprehensive error handling and monitoring capabilities.

---

**Document Version**: 1.0  
**Last Updated**: February 11, 2026  
**Author**: AI Documentation Generator
