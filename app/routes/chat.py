"""
Chat and Query routes - RAG pipeline endpoints.
"""
import os
import time
import asyncio
import logging
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sentence_transformers import SentenceTransformer

from app.database import get_db
from app import schemas, crud
from app.vector_search import semantic_search
from app.services.prompt_templates import build_prompt_from_template
from app.services.llm_service import clean_markdown_formatting

from app.services.openrouter import call_openrouter_chat
from app.services.monitoring import monitoring

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Chat"])

# Initialize embedding model (shared across requests)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize reranking service (shared across requests, lazy loading)
from app.services.reranking_service import get_reranking_service, RerankerType

def rerank_chunks(query: str, chunks: list, top_k: int = 5, reranker_type: str = None) -> list:
    """Rerank chunks using the comprehensive reranking service."""
    try:
        reranking_service = get_reranking_service()
        
        if not reranking_service.is_available():
            logger.debug("No rerankers available, returning original order")
            return chunks[:top_k]
        
        # Convert string type to enum if provided
        reranker_enum = None
        if reranker_type:
            try:
                reranker_enum = RerankerType(reranker_type.lower())
            except ValueError:
                logger.warning(f"⚠️ Unknown reranker type: {reranker_type}. Using default.")
        
        return reranking_service.rerank(query, chunks, top_k, reranker_enum)
    except Exception as e:
        logger.warning(f"⚠️ Reranking failed: {e}. Using original order.")
        return chunks[:top_k]


@router.post("/chat")
async def chat(
    payload: dict,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None, description="Reranker type: cross-encoder, cohere, bge, or llm"),
    limit: int = Query(5)
):
    """
    Chat endpoint - KB + LLM = Answer (RAG Pipeline)
    
    Request body:
    {
        "question": "What is GST?"
    }
    """
    start_time = time.time()
    question = None
    try:
        question = payload.get("question") or payload.get("query_text")
        if not question:
            raise HTTPException(status_code=400, detail="Missing 'question' field")
        
        logger.info(f"📨 Chat request: {question[:100]}")
        
        # Generate session_id if not provided (format: DDMMYYYY)
        session_id = payload.get("session_id")
        if not session_id:
            # Generate session ID in format: DDMMYYYY + short UUID
            date_str = datetime.now().strftime("%d%m%Y")
            short_uuid = str(uuid.uuid4())[:8]
            session_id = f"{date_str}-{short_uuid}"
        
        # Use query endpoint logic
        # Preserve optional language hint from payload (e.g. 'english' or 'tamil')
        query_create = schemas.QueryCreate(
            query_text=question, 
            language=payload.get("language"),
            session_id=session_id
        )
        result = await query_rag(
            payload=query_create,
            db=db,
            query_expansion_enabled=True,  # Query expansion automatically enabled
            reranking_enabled=reranking_enabled,
            reranker_type=reranker_type,
            limit=limit
        )
        
        return {
            "status": "success",
            "answer": result["answer"],
            "important_words": result.get("important_words", [])
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Chat error: {e}", exc_info=True)
        # Record failed request
        latency_ms = int((time.time() - start_time) * 1000)
        try:
            # Get session_id from payload if available
            session_id = payload.get("session_id")
            if not session_id:
                date_str = datetime.now().strftime("%d%m%Y")
                short_uuid = str(uuid.uuid4())[:8]
                session_id = f"{date_str}-{short_uuid}"
            monitoring.record_request(
                query_text=question or "Unknown",
                latency_ms=latency_ms,
                success=False,
                error=str(e),
                session_id=session_id
            )
        except:
            pass
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query")
async def query_rag(
    payload: schemas.QueryCreate,
    db: Session = Depends(get_db),
    query_expansion_enabled: bool = Query(True, description="Enable query expansion (default: True)"),
    expansion_strategy: str = Query(None, description="Expansion strategy: static, llm, hybrid, module_wise, or token_optimized"),
    reranking_enabled: bool = Query(True),
    hybrid_retrieval_enabled: bool = Query(False),
    reranker_type: str = Query(None, description="Reranker type: cross-encoder, cohere, bge, or llm"),
    limit: int = Query(5)
):
    """
    Full RAG Pipeline:
    1. User Query
    2. Query Expansion
    3. Hybrid retrieval (uses same embedding model as ingestion pipeline)
    4. Database (semantic search over knowledge base)
    5. Content Preparation (Merge, Reranking, Trim)
    6. Prompt template (Template, Content, User Query)
    8. Our Data's(KB) + LLM Mistral → Generated answer
    """
    start_time = time.time()
    
    question = payload.get_question_text()
    if not question:
        raise HTTPException(status_code=400, detail="Missing 'question' or 'query_text' field")
    
    # 1️⃣ User Query
    # Generate session_id if not provided
    if not payload.session_id:
        date_str = datetime.now().strftime("%d%m%Y")
        short_uuid = str(uuid.uuid4())[:8]
        payload.session_id = f"{date_str}-{short_uuid}"
    
    # Save query
    query_row = crud.create_query(db, payload)
    
    # Track session immediately after creating query
    if payload.session_id:
        from app.services.session_service import track_session
        try:
            track_session(db, payload.session_id)
        except Exception as e:
            logger.warning(f"Failed to track session in database: {e}")
    
    # 2️⃣ Query Expansion
    expanded_query = question
    important_words = []
    expansion_strategy_used = None
    
    if query_expansion_enabled:
        try:
            from app.services.query_expansion_service import get_expansion_service, ExpansionStrategy
            
            expansion_service = get_expansion_service()
            
            # Determine expansion strategy
            strategy_enum = None
            if expansion_strategy:
                try:
                    # Ensure expansion_strategy is a string before calling .lower()
                    strategy_str = str(expansion_strategy).lower() if expansion_strategy else None
                    if strategy_str:
                        strategy_enum = ExpansionStrategy(strategy_str)
                except (ValueError, AttributeError) as e:
                    logger.warning(f"⚠️ Unknown expansion strategy: {expansion_strategy}. Using default. Error: {e}")
            
            # Get environment variable for default strategy
            default_strategy_env = os.getenv("QUERY_EXPANSION_STRATEGY", "hybrid")
            if not strategy_enum:
                try:
                    # Ensure default_strategy_env is a string
                    default_strategy_str = str(default_strategy_env).lower() if default_strategy_env else "hybrid"
                    strategy_enum = ExpansionStrategy(default_strategy_str)
                except (ValueError, AttributeError) as e:
                    logger.warning(f"⚠️ Invalid default expansion strategy: {default_strategy_env}. Using service default. Error: {e}")
                    strategy_enum = None  # Will use service default
            
            logger.info(f"🔄 Expanding query using strategy: {strategy_enum or 'default'}")
            
            # Perform expansion
            expansion_result = expansion_service.expand(
                query=question,
                strategy=strategy_enum,
                max_tokens=200,
                use_important_words=True
            )
            
            # Extract results (defensive: handle wrong return shape from expansion service)
            expanded_queries = expansion_result.get("expanded_queries", [question])
            if not isinstance(expanded_queries, list):
                expanded_queries = [question] if question else []
            if expanded_queries:
                first = expanded_queries[0]
                expanded_query = first if isinstance(first, str) else (str(first) if first is not None else question)
                if not (expanded_query and expanded_query.strip()):
                    expanded_query = question
                logger.info(f"✅ Query expanded: {question[:50]}... -> {expanded_query[:50]}...")
            else:
                expanded_query = question
            
            important_words = expansion_result.get("important_words", [])
            if not isinstance(important_words, list):
                important_words = []
            important_words = [w for w in important_words if isinstance(w, str) and w.strip()]
            expansion_strategy_used = expansion_result.get("strategy_used", "unknown")
            
            if important_words:
                logger.info(f"✅ Extracted {len(important_words)} important words for highlighting")
            
            # Log detected modules if available
            if "detected_modules" in expansion_result:
                logger.info(f"📦 Detected modules: {expansion_result['detected_modules']}")
                
        except ImportError as e:
            logger.warning(f"⚠️ Query expansion service not available: {e}")
            expanded_query = question
        except Exception as e:
            logger.error(f"❌ Query expansion failed: {e}", exc_info=True)
            expanded_query = question
    else:
        logger.debug("Query expansion disabled")
    
    # 3️⃣ Hybrid retrieval (uses same embedding model as ingestion pipeline)
    try:
        query_embedding = await asyncio.to_thread(
            embedding_model.encode, expanded_query
        )
        query_embedding = query_embedding.tolist()
    except Exception as e:
        logger.error(f"❌ Embedding failed: {e}", exc_info=True)
        latency_ms = int((time.time() - start_time) * 1000)
        try:
            session_id = getattr(payload, "session_id", None) or (getattr(query_row, "session_id", None) if 'query_row' in locals() else None)
            if not session_id:
                date_str = datetime.now().strftime("%d%m%Y")
                short_uuid = str(uuid.uuid4())[:8]
                session_id = f"{date_str}-{short_uuid}"
            monitoring.record_request(
                query_text=question,
                expanded_query=expanded_query if query_expansion_enabled and expanded_query != question else None,
                chunks_retrieved=0,
                latency_ms=latency_ms,
                success=False,
                error=f"Embedding failed: {str(e)}",
                session_id=session_id
            )
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Embedding failed: {str(e)}")
    
    # 4️⃣ Database (semantic search over knowledge base)
    # Get top 30 for reranking (will be re-scored to select best 5)
    search_limit = 30 if reranking_enabled else limit
    logger.info(f"🔍 Searching with limit={search_limit}, reranking={reranking_enabled}, hybrid={hybrid_retrieval_enabled}")
    
    try:
        if hybrid_retrieval_enabled:
            # Use hybrid retrieval (dense + sparse)
            try:
                from app.hybrid_retrievel import hybrid_retrieve, TfidfSparseRetriever, load_documents_from_db
                
                # Load ALL documents from database for sparse retriever initialization
                # This ensures sparse retriever has the full corpus, not just search results
                all_documents = load_documents_from_db(db)
                
                # Initialize sparse retriever if sklearn is available and we have documents
                sparse_retriever = None
                if all_documents:
                    try:
                        sparse_retriever = TfidfSparseRetriever(all_documents)
                        logger.info(f"✅ Sparse retriever initialized with {len(all_documents)} documents")
                    except Exception as e:
                        logger.warning(f"⚠️ Sparse retriever initialization failed: {e}. Using dense only.")
                else:
                    logger.warning("⚠️ No documents found in database for sparse retrieval. Using dense only.")
                
                # Perform hybrid retrieval
                hybrid_results = hybrid_retrieve(
                    db=db,
                    query=expanded_query,
                    query_embedding=query_embedding,
                    sparse_retriever=sparse_retriever,
                    k=search_limit,
                    use_sparse=sparse_retriever is not None
                )
                
                # Convert hybrid results to standard format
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
            except ImportError as e:
                logger.warning(f"⚠️ Hybrid retrieval module not available: {e}. Falling back to dense search.")
                chunks = semantic_search(db, query_embedding, top_k=search_limit)
            except Exception as e:
                logger.error(f"❌ Hybrid retrieval failed: {e}. Falling back to dense search.", exc_info=True)
                chunks = semantic_search(db, query_embedding, top_k=search_limit)
        else:
            # Use standard dense search
            chunks = semantic_search(db, query_embedding, top_k=search_limit)
    except Exception as e:
        logger.error(f"❌ Retrieval failed: {e}", exc_info=True)
        db.rollback()
        chunks = []
        # Record failed request
        latency_ms = int((time.time() - start_time) * 1000)
        try:
            # Get session_id from payload or query_row
            session_id = getattr(payload, "session_id", None) or (getattr(query_row, "session_id", None) if 'query_row' in locals() else None)
            if not session_id:
                date_str = datetime.now().strftime("%d%m%Y")
                short_uuid = str(uuid.uuid4())[:8]
                session_id = f"{date_str}-{short_uuid}"
            monitoring.record_request(
                query_text=question,
                expanded_query=expanded_query if query_expansion_enabled else None,
                chunks_retrieved=0,
                latency_ms=latency_ms,
                success=False,
                error=f"Retrieval failed: {str(e)}",
                session_id=session_id
            )
        except:
            pass
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")
    
    # Log retrieved chunks metadata
    logger.info("RETRIEVED CHUNKS:")
    for i, r in enumerate(chunks, start=1):
        meta = r.get("metadata", {}) if isinstance(r, dict) else getattr(r, "metadata", {})
        logger.info(f"  Chunk {i}: {meta}")
    
    # 5️⃣ Content Preparation (Merge, Reranking, Trim)
    logger.info(f"📦 Content Preparation: Starting with {len(chunks)} chunks from retrieval")
    
    # Step 5.1: Merge - Ensure all chunks are in consistent format and have text content
    merged_chunks = []
    for i, chunk in enumerate(chunks):
        # Normalize chunk structure - try all possible field names
        chunk_text = chunk.get("text") or chunk.get("content") or chunk.get("chunk_text") or ""
        
        # If still empty, check nested structures
        if not chunk_text or not chunk_text.strip():
            # Check if chunk has a nested 'doc' structure (from hybrid retrieval)
            if "doc" in chunk:
                doc = chunk.get("doc", {})
                chunk_text = doc.get("text") or doc.get("content") or doc.get("chunk_text") or ""
        
        # Only proceed if we have text content
        if chunk_text and chunk_text.strip():
            normalized_chunk = {
                "id": chunk.get("id") or chunk.get("doc", {}).get("id"),
                "text": chunk_text,
                "content": chunk_text,  # Ensure both fields are set
                "metadata": chunk.get("metadata") or chunk.get("doc", {}).get("metadata", {}),
                "score": chunk.get("score", chunk.get("final_score", 0.0))  # Preserve score if available
            }
            merged_chunks.append(normalized_chunk)
        else:
            logger.warning(f"⚠️ Merge: Skipping chunk {i+1} - no text content found. Keys: {list(chunk.keys())}")
    
    logger.info(f"✅ Merge: {len(merged_chunks)} chunks after merging (removed {len(chunks) - len(merged_chunks)} empty/invalid chunks)")
    chunks = merged_chunks
    
    # Step 5.2: Reranking (only if we have chunks)
    chunks_reranked_count = 0
    reranker_type_used = None
    if not chunks:
        logger.error("❌ Content Preparation: No valid chunks after merge. Skipping reranking.")
    elif reranking_enabled and chunks:
        try:
            # Get reranker type from query parameter or environment
            reranker_type_env = os.getenv("RERANKER_TYPE", "cross-encoder")
            reranker_type_to_use = reranker_type or reranker_type_env
            
            reranking_service = get_reranking_service()
            available_types = reranking_service.get_available_types()
            
            logger.info(f"🔄 Reranking: Processing {len(chunks)} chunks using reranker type: {reranker_type_to_use} (available: {available_types})")
            original_count = len(chunks)
            chunks = rerank_chunks(question, chunks, top_k=limit, reranker_type=reranker_type_to_use)
            chunks_reranked_count = len(chunks)
            reranker_type_used = reranker_type_to_use
            
            if chunks_reranked_count > 0:
                logger.info(f"✅ Reranking: Reduced {original_count} chunks to {chunks_reranked_count} top results using {reranker_type_to_use}")
            else:
                logger.warning(f"⚠️ Reranking returned no chunks. Using original order.")
                chunks = chunks[:limit] if len(chunks) > 0 else []
        except Exception as e:
            logger.warning(f"⚠️ Reranking failed: {e}. Using original order.")
            chunks = chunks[:limit]
    else:
        chunks = chunks[:limit]
    
    # Step 5.3: Trim - Limit to final number of chunks
    if chunks:
        chunks = chunks[:limit]
        logger.info(f"✅ Trim: Final {len(chunks)} chunks after trimming to limit={limit}")
    else:
        logger.warning("⚠️ Trim: No chunks to trim")
    
    logger.info(f"📚 Content Preparation complete: {len(chunks)} chunks ready for context building")
    
    # 6️⃣ Prompt template (Template, Content, User Query)
    # Build context (Merge chunks into single context string)
    logger.info(f"🔨 Building context from {len(chunks)} chunks")
    # Reduced to prevent token limit issues (32768 max tokens, prompt uses ~2000, so context should be ~8000 chars max)
    MAX_CONTEXT_CHARS = 8000
    MAX_CHUNKS_FOR_CONTEXT = 5  # Limit chunks to prevent token overflow
    context_parts = []
    current_len = 0

    if not chunks:
        logger.warning("⚠️ No chunks retrieved. Knowledge base may be empty.")
        context = "No specific context available from knowledge base."
    else:
        # Debug: Log first chunk structure
        if chunks:
            logger.debug(f"🔍 First chunk keys: {list(chunks[0].keys())}")
            logger.debug(f"🔍 First chunk sample: {str(chunks[0])[:200]}")
        
        # Limit chunks to prevent token overflow
        chunks_to_use = chunks[:MAX_CHUNKS_FOR_CONTEXT] if len(chunks) > MAX_CHUNKS_FOR_CONTEXT else chunks
        if len(chunks) > MAX_CHUNKS_FOR_CONTEXT:
            logger.info(f"⚠️ Limiting context to {MAX_CHUNKS_FOR_CONTEXT} chunks (from {len(chunks)}) to prevent token limit issues")
        
        for i, c in enumerate(chunks_to_use):
            # Try multiple ways to get chunk text (handle reranking metadata)
            chunk_text = c.get('text') or c.get('content') or c.get('chunk_text') or ''
            
            # If chunk_text is still empty, try to get from nested structure
            if not chunk_text or not chunk_text.strip():
                # Check if reranking wrapped the chunk
                if '_rerank_metadata' in c:
                    # Chunk might be wrapped, try original structure
                    chunk_text = c.get('text') or c.get('content') or ''
                
                # If still empty, log warning and skip
                if not chunk_text or not chunk_text.strip():
                    logger.warning(f"⚠️ Empty chunk {i+1} detected. Keys: {list(c.keys())}")
                    continue
            
            # Truncate chunk text if too long (max 1500 chars per chunk to prevent token overflow)
            MAX_CHUNK_CHARS = 1500
            if len(chunk_text) > MAX_CHUNK_CHARS:
                chunk_text = chunk_text[:MAX_CHUNK_CHARS] + "... [truncated]"
                logger.debug(f"⚠️ Truncated chunk {i+1} from {len(c.get('text', ''))} to {MAX_CHUNK_CHARS} chars")
            
            # Get source and optional type/ids from metadata
            metadata = c.get('metadata', {})
            if isinstance(metadata, dict):
                source = metadata.get('source') or metadata.get('source_name') or metadata.get('file_path') or 'unknown'
                doc_type = metadata.get('doc_type') or metadata.get('type') or metadata.get('category') or ''
            elif metadata:
                source = str(metadata) if metadata else 'unknown'
                doc_type = ''
            else:
                source = 'unknown'
                doc_type = ''
            chunk_id = c.get('id', '')
            id_part = f" [ID: {chunk_id}]" if chunk_id else ""
            type_part = f" [{doc_type}]" if doc_type else ""
            block = f"[Source: {source}{id_part}{type_part}]\n{chunk_text}\n\n"

            if current_len + len(block) > MAX_CONTEXT_CHARS:
                logger.info(f"⚠️ Reached MAX_CONTEXT_CHARS limit ({MAX_CONTEXT_CHARS}). Stopping context building at chunk {i+1}")
                break

            context_parts.append(block)
            current_len += len(block)
            logger.debug(f"✅ Added chunk {i+1} to context ({len(chunk_text)} chars)")

        context = "".join(context_parts)
        
        # Log if context is still empty after processing chunks
        if not context or not context.strip():
            logger.error(f"❌ Context is empty after processing {len(chunks)} chunks!")
            if chunks:
                logger.error(f"❌ First chunk structure: {chunks[0]}")
                logger.error(f"❌ First chunk text field: '{chunks[0].get('text', 'NOT FOUND')}'")
                logger.error(f"❌ First chunk content field: '{chunks[0].get('content', 'NOT FOUND')}'")
            context = "No specific context available from knowledge base."
        else:
            logger.info(f"✅ Built context with {len(context_parts)} chunks ({len(context)} chars)")
    
    # Create prompt template
    logger.info(f"📝 Creating prompt (context length: {len(context)} chars)")
    prompt = build_prompt_from_template(
        template_id="rag",
        params={
            "retrieved_context": context,
            "user_query": question,
            "template_ids_note": "APPLICABLE FORMATS: General Q&A (qa), Section Reference (section_reference) — structure your answer using these when relevant.\n\n",
        }
    )
    logger.debug(f"📋 Generated prompt length: {len(prompt)} chars")
    
    # Verify prompt template includes KB context
    if "KNOWLEDGE BASE CONTEXT" in prompt and context and context.strip() and context != "No specific context available from knowledge base.":
        logger.info(f"✅ Prompt template: KB context included ({len(context)} chars)")
    elif not context or context == "No specific context available from knowledge base.":
        logger.warning("⚠️ Prompt template: No KB context available - answer may be generic")
    else:
        logger.warning("⚠️ Prompt template: KB context may not be properly included")
    
    # 8️⃣ Our Data's(KB) + LLM Mistral → Generated answer
    logger.info(f"🤖 Generated Answer: Processing with KB Data + LLM Mistral")
    answer = ""
    llm_model = None
    llm_result = None
    
    # Check if Mistral is enabled (thread-safe access)
    with monitoring.lock:
        mistral_enabled = monitoring.model_settings.get("mistral_enabled", True)
    
    logger.info(f"🔍 Mistral enabled status: {mistral_enabled}")
    
    if not mistral_enabled:
        logger.warning("⚠️ Mistral model is disabled. Using KB data only.")
        # Use KB data directly
        answer = f"Based on knowledge base documents:\n{context[:2000]}"
    else:
        try:
            api_key = os.getenv("OPENROUTER_API_KEY")
            model = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
            
            if api_key:
                logger.info(f"🔑 Using LLM model: {model}")
                logger.info(f"📊 Input: KB Data ({len(context)} chars) + User Query + Prompt Template")
                try:
                    # Call LLM with constructed prompt (KB Data + User Query)
                    llm_response = call_openrouter_chat(prompt, api_key, model)
                    # Store LLM result for token counting and metadata extraction
                    llm_result = llm_response
                    raw_content = llm_response.get("content") or ""
                    
                    # Log source information to terminal
                    logger.info("📚 SOURCES USED FOR THIS ANSWER:")
                    for i, c in enumerate(chunks, start=1):
                        source = c.get('metadata', {}).get('source') or c.get('metadata', {}).get('source_name') or c.get('metadata', {}).get('file_path') or 'Unknown'
                        logger.info(f"   [SOURCE {i}] {source}")
                    
                    # Answer cleanup (defensive: each step wrapped so one failure doesn't lose the answer)
                    try:
                        answer = clean_markdown_formatting(raw_content)
                    except Exception as e:
                        logger.warning(f"⚠️ clean_markdown_formatting failed: {e}. Using raw content.")
                        answer = raw_content
                    
                    # Force bullet style to match UI
                    answer = answer.replace("\n- ", "\n• ")
                    
                    # Normalize spacing: one blank line between title and first bullet, between sections
                    import re
                    # Remove duplicate "Answer:" at start
                    answer = re.sub(r'^(Answer:\s*)+', 'Answer:\n\n', answer, flags=re.IGNORECASE)
                    # Replace " --- " separator with blank line
                    answer = answer.replace(' --- ', '\n\n')
                    # Ensure one blank line between section title and first bullet
                    answer = re.sub(r'^(\d+\.\s+.+)\n(• )', r'\1\n\n\2', answer, flags=re.MULTILINE)
                    # Ensure one blank line before next section title (after bullet list)
                    answer = re.sub(r'(• [^\n]+)\n(\d+\.\s+)', r'\1\n\n\2', answer, flags=re.MULTILINE)
                    
                    try:
                        answer = re.sub(r'\[SOURCE\s+\d+\]', '', answer)
                        answer = re.sub(r'\[Chunk\s+\d+\]', '', answer)
                        answer = re.sub(r'\[Source\s+\d+\]', '', answer, flags=re.IGNORECASE)
                        # Collapse only spaces/tabs (preserve newlines for structure)
                        answer = re.sub(r'[ \t]+', ' ', answer)
                        answer = answer.strip()
                    except Exception as e:
                        logger.warning(f"⚠️ Citation cleanup failed: {e}")
                    
                    if important_words:
                        try:
                            from app.services.llm_service import highlight_answer_with_keywords
                            answer = highlight_answer_with_keywords(answer, important_words)
                        except Exception as e:
                            logger.warning(f"⚠️ highlight_answer_with_keywords failed: {e}")
                    
                    llm_model = llm_response.get("model", model)
                    kb_chars = len(context)
                    llm_chars = len(answer)
                    total_chars = kb_chars + llm_chars
                    logger.info(f"✅ Generated Answer: LLM response received ({llm_chars} chars) from {llm_model}")
                    logger.info(f"📊 Output: Generated answer combining KB Data + LLM reasoning — KB response ({kb_chars} chars), LLM response ({llm_chars} chars), total response ({total_chars} chars)")
                except HTTPException as http_err:
                    logger.error(f"❌ LLM HTTP error: {http_err.detail}")
                    raise http_err
            else:
                # Fallback: Use KB data only
                answer = f"Based on knowledge base documents:\n{context[:2000]}"
                logger.warning("⚠️ OPENROUTER_API_KEY not set. Using KB data only.")
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"❌ LLM call failed: {e}", exc_info=True)
            # Fallback: Use KB data only
            answer = f"Based on knowledge base documents:\n{context[:2000]}"
    
    # Note: session_id will be passed when recording the request below
    
    # 9️⃣ Save response
    latency_ms = int((time.time() - start_time) * 1000)
    
    # Extract source names from chunks (before saving response)
    source_names = []
    for c in chunks:
        source = c.get('metadata', {}).get('source', '') or c.get('source_name', '')
        if source and source not in source_names:
            source_names.append(source)
    
    # Get token counts from LLM result if available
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
        # Get TTFT from LLM result
        ttft_ms = llm_result.get("ttft_ms")
    
    # Prepare response metadata
    response_metadata = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "ttft_ms": ttft_ms,
        "chunks_retrieved": len(chunks),
        "source_names": source_names
    }
    
    response_create = schemas.ResponseCreate(
        query_id=query_row.id,
        response_text=answer,
        retrieved_context_ids=[c.get("id") for c in chunks if c.get("id")],
        llm_model=llm_model,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        response_metadata=response_metadata
    )
    try:
        crud.create_response(db, response_create)
    except Exception as e:
        logger.error(f"❌ Failed to save response to database: {e}", exc_info=True)
        try:
            db.rollback()
        except Exception:
            pass
        # Still return the answer to the user; only DB save failed
    
    # 🔟 Record monitoring metrics
    try:
        
        # Get session_id for tracking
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
    
    # Return response - ONLY final answer visible (no internal layers)
    return {
        "question": question,
        "answer": answer,
        "reply": answer,  # Frontend expects 'reply' field
        "important_words": important_words
    }

