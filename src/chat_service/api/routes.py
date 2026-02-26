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
from typing import Optional

from src.db_service.database import get_db
from src.db_service import crud, models
from src.shared import schemas
from src.shared.security import get_current_user_email, get_user_id_for_db
from src.chat_service.application.chat_service import ChatService

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Chat"])

# Authenticated email is used as user_id app-wide (DB, sessions). Injected via get_current_user_email.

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
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Chat endpoint - KB + LLM = Answer (RAG Pipeline)
    Uses get_or_create_active_session() to reuse existing active session or create new one.
    user_id in DB is only authenticated user email (from JWT); unauthenticated uses anonymous sentinel.
    """
    start_time = time.time()
    try:
        question = payload.get("question") or payload.get("query_text")
        if not question:
            raise HTTPException(status_code=400, detail="Missing 'question' field")
        
        logger.info(f"📨 Chat request: {question[:100]}")
        
        # Session will be handled by ChatService._ensure_session() using get_or_create_active_session()
        # user_id = email from JWT only, or anonymous sentinel; payload user_id is never used for auth
        is_temporary = payload.get("is_temporary", False)
        user_id = get_user_id_for_db(current_user_email)
        
        # session_id will be set by ChatService._ensure_session() based on active session
        query_create = schemas.QueryCreate(
            query_text=question,
            language=payload.get("language"),
            session_id=None,  # Will be set by ChatService._ensure_session()
            is_temporary=is_temporary,
            user_id=user_id,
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
        
        # Return format expected by frontend (session_id from active session)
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
            "session_id": result.get("session_id"),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/query")
async def chat_query(
    payload: dict,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None, description="Reranker type: cross-encoder, cohere, bge, or llm"),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(False, description="Enable hybrid retrieval (dense + sparse BM25)"),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Chat query endpoint - same as POST /chat (RAG pipeline).
    Uses get_or_create_active_session; user_id is authenticated email only or anonymous sentinel.
    """
    return await chat(
        payload=payload,
        db=db,
        reranking_enabled=reranking_enabled,
        reranker_type=reranker_type,
        limit=limit,
        hybrid_retrieval_enabled=hybrid_retrieval_enabled,
        current_user_email=current_user_email,
    )


@router.post("/chat/new")
async def new_chat(
    payload: dict = {},
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Create a new session and return new session_id. Previous history is not removed (no soft delete).
    user_id is authenticated email only, or anonymous sentinel when not authenticated.
    """
    try:
        from src.auth_service.application.session_service import create_new_session

        user_id = get_user_id_for_db(current_user_email)
        new_session = create_new_session(db, user_id)

        return {
            "status": "success",
            "session_id": new_session.session_id,
            "message": "New chat session created"
        }
    except Exception as e:
        logger.error(f"❌ New chat session creation failed: {e}", exc_info=True)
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
    limit: int = Query(5),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Full RAG Pipeline Endpoint. user_id is set from authenticated email (JWT) only, or anonymous sentinel; payload user_id is ignored.
    """
    try:
        # Override payload.user_id with auth: email only or anonymous
        payload.user_id = get_user_id_for_db(current_user_email)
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


# =============================================================================
# Favourites (messages with react != "no_react")
# =============================================================================

@router.get("/favourites", response_model=list[schemas.ChatMessageOut])
def get_user_favourites(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Get all favourite messages for the current user (across all sessions).
    Requires authentication (cookie or Authorization: Bearer). user_id is email only.
    """
    if not current_user_email:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    
    return crud.get_favourites_by_user(db, current_user_email, limit=limit)


# =============================================================================
# Session history (ChatGPT-style sidebar)
# =============================================================================

@router.get("/sessions/history")
def get_sessions_history(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Return sessions for the current user (exclude deleted), sorted latest first.
    user_id is authenticated email only, or anonymous sentinel when not authenticated.
    """
    user_id = get_user_id_for_db(current_user_email)
    service = ChatService(db, embedding_model)
    return service.get_user_history(user_id, limit=limit)


@router.patch("/sessions/{session_id}/history")
def update_session_history_title(
    session_id: str,
    data: schemas.SessionHistoryTitleUpdate,
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Rename chat title for sidebar. Saves to chat_sessions.history.title in database.
    Verifies session belongs to current user (email only).
    """
    user_id = get_user_id_for_db(current_user_email)
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only rename your own sessions.")
    service = ChatService(db, embedding_model)
    if not service.update_session_title(session_id, data.title, user_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "success", "session_id": session_id, "title": data.title.strip()[:200]}


@router.get("/sessions/{session_id}/messages")
def get_session_messages(
    session_id: str,
    limit: int = Query(500, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Return full conversation for a session. Verifies session belongs to current user (email or anonymous).
    """
    user_id = get_user_id_for_db(current_user_email)
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only access your own sessions.")
    service = ChatService(db, embedding_model)
    return service.get_session_messages(session_id, limit=limit)


@router.get("/sessions/{session_id}/favourites", response_model=list[schemas.ChatMessageOut])
def get_session_favourites(
    session_id: str,
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Get favourite messages for a specific session.
    Requires authentication (cookie or Authorization: Bearer). user_id is email only.
    """
    if not current_user_email:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    
    # Verify session ownership
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != current_user_email:
        raise HTTPException(status_code=403, detail="You can only access your own sessions.")
    
    return crud.get_chat_messages_by_session(db, session_id, favourites_only=True, limit=limit)


# =============================================================================
# Single emoji reaction (POST /chat/react, GET /chat/react/{message_id})
# =============================================================================

# =============================================================================
# Edit question & regenerate answer (ChatGPT-style; same rows, no new tables)
# =============================================================================

@router.post("/chat/edit")
async def chat_edit(
    data: schemas.ChatEditBody,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(False),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Edit user question and regenerate answer. Requires auth; user_id is email only.
    """
    if not current_user_email:
        raise HTTPException(status_code=401, detail="Authentication required.")
    service = ChatService(db, embedding_model)
    service.edit_query(data.query_id, data.new_text.strip(), current_user_email)
    result = await service.regenerate_response(
        data.query_id,
        reranking_enabled=reranking_enabled,
        reranker_type=reranker_type,
        limit=limit,
        hybrid_retrieval_enabled=hybrid_retrieval_enabled,
        query_expansion_enabled=True,
    )
    return {
        "status": "success",
        "answer": result["answer"],
        "query_text": data.new_text.strip(),
        "query_id": result["query_id"],
        "response_id": result["response_id"],
        "edited": True,
    }


@router.post("/chat/regenerate")
async def chat_regenerate(
    data: schemas.ChatRegenerateBody,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(False),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Regenerate answer for the same question. Requires auth; user_id is email only.
    """
    if not current_user_email:
        raise HTTPException(status_code=401, detail="Authentication required.")
    # Verify query belongs to user's session
    query_row = crud.get_query_by_id(db, data.query_id)
    if not query_row:
        raise HTTPException(status_code=404, detail="Query not found")
    session = crud.get_chat_session_by_session_id(db, query_row.session_id or "")
    if not session or session.user_id != current_user_email:
        raise HTTPException(status_code=403, detail="You can only regenerate your own messages")
    service = ChatService(db, embedding_model)
    result = await service.regenerate_response(
        data.query_id,
        reranking_enabled=reranking_enabled,
        reranker_type=reranker_type,
        limit=limit,
        hybrid_retrieval_enabled=hybrid_retrieval_enabled,
        query_expansion_enabled=True,
    )
    return {
        "status": "success",
        "answer": result["answer"],
        "query_id": result["query_id"],
        "response_id": result["response_id"],
    }


@router.post("/chat/react", response_model=schemas.ChatMessageOut)
def set_reaction(
    data: schemas.ReactSetBody,
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Set the single emoji reaction for a message. Requires auth; user_id is email only.
    """
    if not current_user_email:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    if not crud.verify_message_ownership(db, data.message_id, current_user_email):
        raise HTTPException(status_code=403, detail="You can only react to your own messages.")
    service = ChatService(db, embedding_model)
    return service.set_message_reaction(data.message_id, current_user_email, data.emoji)


@router.get("/chat/react/{message_id}", response_model=schemas.ReactGetResponse)
def get_reaction(
    message_id: int,
    db: Session = Depends(get_db),
    current_user_email: Optional[str] = Depends(get_current_user_email),
):
    """
    Return the stored emoji for the message. Requires auth; user_id is email only.
    """
    if not current_user_email:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    if not crud.verify_message_ownership(db, message_id, current_user_email):
        raise HTTPException(status_code=403, detail="You can only view reactions for your own messages.")
    service = ChatService(db, embedding_model)
    emoji = service.get_message_reaction(message_id)
    return schemas.ReactGetResponse(emoji=emoji)
