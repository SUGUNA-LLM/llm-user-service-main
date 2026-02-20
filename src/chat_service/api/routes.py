"""
Chat and Query routes - RAG pipeline endpoints.
Refactored to use ChatService (Controller Pattern).
"""
import logging
import uuid
import time
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sentence_transformers import SentenceTransformer

from src.db_service.database import get_db
from src.shared import schemas
from src.chat_service.application.chat_service import ChatService

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Chat"])

# Initialize embedding model (shared across requests)
# TODO: Move this to a dedicated ModelService or Singleton to avoid circular imports
try:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:
    logger.error(f"Failed to load embedding model: {e}")
    embedding_model = None

#the chat creation point
@router.post("/chat")
async def chat(
    payload: dict,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None, description="Reranker type: cross-encoder, cohere, bge, or llm"),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(False, description="Enable hybrid retrieval (dense + sparse BM25)"),
):
    """
    Chat endpoint - KB + LLM = Answer (RAG Pipeline)
    Delegates to ChatService.
    """
    start_time = time.time()
    try:
        question = payload.get("question") or payload.get("query_text")
        if not question:
            raise HTTPException(status_code=400, detail="Missing 'question' field")
        
        logger.info(f"📨 Chat request: {question[:100]}")
        
        # Session setup
        session_id = payload.get("session_id")
        if not session_id:
            date_str = datetime.now().strftime("%d%m%Y")
            short_uuid = str(uuid.uuid4())[:8]
            session_id = f"{date_str}-{short_uuid}"
            
        is_temporary = payload.get("is_temporary", False)
        user_id = payload.get("user_id") or ""
        
        query_create = schemas.QueryCreate(
            query_text=question,
            language=payload.get("language"),
            session_id=session_id,
            is_temporary=is_temporary,
            user_id=user_id or None,
        )
        
        service = ChatService(db, embedding_model)
        result = await service.process_chat(
            payload=query_create,
            reranking_enabled=reranking_enabled,
            reranker_type=reranker_type,
            limit=limit,
            hybrid_retrieval_enabled=hybrid_retrieval_enabled,
            query_expansion_enabled=True # Default for chat endpoint
        )
        
        # Return format expected by frontend
        return {
            "status": "success",
            "answer": result["answer"],
            "reply": result["answer"],
            "important_words": result.get("important_words", []),
            "language_response": result.get("language_response"),
            "tags": result.get("tags", []),
            "query_id": result.get("query_id"),
            "response_id": result.get("response_id"),
            "message_id": result.get("message_id"),
            "session_id": session_id,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Chat error: {e}", exc_info=True)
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
    Full RAG Pipeline Endpoint
    Delegates to ChatService.
    """
    try:
        service = ChatService(db, embedding_model)
        return await service.process_chat(
            payload=payload,
            reranking_enabled=reranking_enabled,
            reranker_type=reranker_type,
            limit=limit,
            hybrid_retrieval_enabled=hybrid_retrieval_enabled,
            query_expansion_enabled=query_expansion_enabled,
            expansion_strategy=expansion_strategy
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Query RAG failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
