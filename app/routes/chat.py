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
from app.services.llm_service import create_prompt
from app.services.openrouter import call_openrouter_chat
from app.services.monitoring import monitoring

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Chat"])

# Initialize embedding model (shared across requests)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def rerank_chunks(query: str, chunks: list, top_k: int = 5) -> list:
    """Rerank chunks using cross-encoder if available."""
    try:
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')
        
        pairs = [[query, chunk.get("text", chunk.get("content", ""))] for chunk in chunks]
        scores = reranker.predict(pairs)
        
        # Combine chunks with scores
        scored_chunks = list(zip(chunks, scores))
        # Sort by score (descending)
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        # Return top_k chunks
        return [chunk for chunk, _ in scored_chunks[:top_k]]
    except Exception as e:
        logger.warning(f"Reranking not available: {e}")
        return chunks[:top_k]


@router.post("/chat")
async def chat(
    payload: dict,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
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
            query_expansion_enabled=False,  # Query expansion optional
            reranking_enabled=reranking_enabled,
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
    query_expansion_enabled: bool = Query(False),
    reranking_enabled: bool = Query(True),
    limit: int = Query(5)
):
    """
    Full RAG pipeline:
    1. Embedding
    2. Semantic search (pgvector)
    3. Reranking (optional)
    4. LLM generation
    """
    start_time = time.time()
    
    question = payload.get_question_text()
    if not question:
        raise HTTPException(status_code=400, detail="Missing 'question' or 'query_text' field")
    
    # 1️⃣ Generate session_id if not provided
    if not payload.session_id:
        date_str = datetime.now().strftime("%d%m%Y")
        short_uuid = str(uuid.uuid4())[:8]
        payload.session_id = f"{date_str}-{short_uuid}"
    
    # 1️⃣ Save query
    query_row = crud.create_query(db, payload)
    
    # Track session immediately after creating query
    if payload.session_id:
        from app.services.session_service import track_session
        try:
            track_session(db, payload.session_id)
        except Exception as e:
            logger.warning(f"Failed to track session in database: {e}")
    
    # 2️⃣ Query expansion (optional - requires query_expansion module)
    # Always try to get important words, even if query expansion is disabled
    expanded_query = question
    important_words = []
    try:
        from app.query_expansion.tax_vocabulary import expand_query as expand_query_func
        expansion_result = expand_query_func(question)
        if isinstance(expansion_result, dict):
            # New format with important_words
            important_words = expansion_result.get("important_words", [])
            expanded_queries = expansion_result.get("expanded_queries", [])
            if expanded_queries and query_expansion_enabled:
                # Use first expanded query or original
                expanded_query = expanded_queries[0] if expanded_queries else question
                logger.info(f"✅ Query expanded: {question} -> {expanded_query}")
            else:
                expanded_query = question
            if important_words:
                logger.info(f"✅ Extracted {len(important_words)} important words for highlighting")
        else:
            # Old format (string)
            if query_expansion_enabled and expansion_result and expansion_result != question:
                expanded_query = expansion_result
                logger.info(f"✅ Query expanded: {question} -> {expanded_query}")
            else:
                expanded_query = question
    except ImportError as e:
        logger.warning(f"⚠️ Query expansion module not available: {e}")
        expanded_query = question
    except Exception as e:
        logger.error(f"❌ Query expansion failed: {e}", exc_info=True)
        expanded_query = question
    
    # 3️⃣ Embed question
    query_embedding = await asyncio.to_thread(
        embedding_model.encode, expanded_query
    )
    query_embedding = query_embedding.tolist()
    
    # 4️⃣ Retrieval
    search_limit = limit * 2 if reranking_enabled else limit
    logger.info(f"🔍 Searching with limit={search_limit}, reranking={reranking_enabled}")
    
    try:
        chunks = semantic_search(db, query_embedding, top_k=search_limit)
    except Exception as e:
        logger.error(f"❌ Semantic search failed: {e}", exc_info=True)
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
                error=f"Semantic search failed: {str(e)}",
                session_id=session_id
            )
        except:
            pass
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")
    
    # 5️⃣ Reranking (optional)
    if reranking_enabled and chunks:
        try:
            logger.info(f"🔄 Reranking {len(chunks)} chunks")
            chunks = rerank_chunks(question, chunks, top_k=limit)
            logger.info(f"✅ Reranked to {len(chunks)} chunks")
        except Exception as e:
            logger.warning(f"⚠️ Reranking failed: {e}. Using original order.")
            chunks = chunks[:limit]
    else:
        chunks = chunks[:limit]
    
    logger.info(f"📚 Retrieved {len(chunks)} chunks for context")
    
    # 6️⃣ Build context
    MAX_CONTEXT_CHARS = 6000
    context_parts = []
    current_len = 0

    for c in chunks:
        chunk_text = c.get('text', c.get('content', ''))
        source = c.get('metadata', {}).get('source', 'unknown')
        block = f"[Source: {source}]\n{chunk_text}\n\n"

        if current_len + len(block) > MAX_CONTEXT_CHARS:
            break

        context_parts.append(block)
        current_len += len(block)

    context = "".join(context_parts)
    
    # 7️⃣ Create prompt
    logger.info(f"📝 Creating prompt (context length: {len(context)} chars)")
    # Pass preferred language from the incoming payload (if provided)
    preferred_lang = getattr(payload, "language", None)
    prompt = create_prompt(context, question, preferred_language=preferred_lang)
    
    # 8️⃣ Call LLM
    logger.info(f"🤖 Calling LLM...")
    answer = ""
    llm_model = None
    llm_result = None
    
    # Check if Mistral is enabled (thread-safe access)
    with monitoring.lock:
        mistral_enabled = monitoring.model_settings.get("mistral_enabled", True)
    
    logger.info(f"🔍 Mistral enabled status: {mistral_enabled}")
    
    if not mistral_enabled:
        logger.warning("⚠️ Mistral model is disabled. Using document-based response only.")
        answer = f"Based on documents:\n{context[:2000]}"
    else:
        try:
            api_key = os.getenv("OPENROUTER_API_KEY")
            model = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
            
            if api_key:
                logger.info(f"🔑 Using LLM model: {model}")
                try:
                    llm_result = call_openrouter_chat(prompt, api_key, model)
                    answer = llm_result.get("content", "")
                    # Clean markdown formatting from response
                    from app.services.llm_service import clean_markdown_formatting, highlight_answer_with_keywords
                    answer = clean_markdown_formatting(answer)
                    # Highlight important words and titles
                    if important_words:
                        answer = highlight_answer_with_keywords(answer, important_words)
                    llm_model = llm_result.get("model", model)
                    logger.info(f"✅ LLM response received ({len(answer)} chars)")
                except HTTPException as http_err:
                    logger.error(f"❌ LLM HTTP error: {http_err.detail}")
                    raise http_err
            else:
                answer = f"Based on documents:\n{context[:2000]}"
                logger.warning("⚠️ OPENROUTER_API_KEY not set. Using fallback answer.")
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"❌ LLM call failed: {e}", exc_info=True)
            answer = f"Based on documents:\n{context[:2000]}"
    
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
    crud.create_response(db, response_create)
    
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
    
    return {
        "question": question,
        "answer": answer,
        "important_words": important_words,
        "chunks": [
            {
                "id": c.get("id"),
                "content": c.get("text", c.get("content", "")),
                "metadata": c.get("metadata", {})
            }
            for c in chunks
        ],
        "query_expansion_enabled": query_expansion_enabled,
        "reranking_enabled": reranking_enabled,
        "latency_ms": latency_ms
    }

