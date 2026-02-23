"""
Chat and Query routes - RAG pipeline endpoints.
Refactored to use ChatService (Controller Pattern).
"""
import logging
import uuid
import time
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query, Header
from sqlalchemy.orm import Session
from sentence_transformers import SentenceTransformer
from typing import Optional

from src.db_service.database import get_db
from src.db_service import crud, models
from src.shared import schemas
from src.chat_service.application.chat_service import ChatService

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Chat"])


def get_current_user_id(
    user_id: Optional[str] = Header(None, alias="X-User-ID"),
    authorization: Optional[str] = Header(None)
) -> Optional[str]:
    """Extract user_id from header or authorization token. Returns None if not provided."""
    # TODO: Implement proper JWT token extraction if authorization header is used
    # For now, use X-User-ID header or extract from token
    if user_id:
        return user_id
    # If authorization header exists, extract user_id from token
    # This is a placeholder - implement proper JWT decoding
    return None

# Initialize embedding model (shared across requests)
# TODO: Move this to a dedicated ModelService or Singleton to avoid circular imports
try:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:
    logger.error(f"Failed to load embedding model: {e}")
    embedding_model = None

@router.post("/chat")
async def chat(
    payload: dict,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None, description="Reranker type: cross-encoder, cohere, bge, or llm"),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(False, description="Enable hybrid retrieval (dense + sparse BM25)"),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Chat endpoint - KB + LLM = Answer (RAG Pipeline)
    Uses get_or_create_active_session() to reuse existing active session or create new one.
    Delegates to ChatService.
    """
    start_time = time.time()
    try:
        question = payload.get("question") or payload.get("query_text")
        if not question:
            raise HTTPException(status_code=400, detail="Missing 'question' field")
        
        logger.info(f"📨 Chat request: {question[:100]}")
        
        # Session will be handled by ChatService._ensure_session() using get_or_create_active_session()
        # Frontend can optionally send session_id, but backend will use active session for user
        is_temporary = payload.get("is_temporary", False)
        # Use user_id from header first, then from payload, then fallback
        user_id = current_user_id or payload.get("user_id") or "anonymous"
        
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
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Chat query endpoint - same as POST /chat (RAG pipeline).
    Uses get_or_create_active_session; first message creates session, all further reuse it.
    """
    return await chat(
        payload=payload,
        db=db,
        reranking_enabled=reranking_enabled,
        reranker_type=reranker_type,
        limit=limit,
        hybrid_retrieval_enabled=hybrid_retrieval_enabled,
        current_user_id=current_user_id,
    )


@router.post("/chat/new")
async def new_chat(
    payload: dict = {},
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Create a new session and return new session_id. Previous history is not removed (no soft delete).
    Router delegates to session_service; no DB logic here.
    """
    try:
        from src.auth_service.application.session_service import create_new_session

        user_id = current_user_id or payload.get("user_id") or "anonymous"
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


# =============================================================================
# Favourite (Like/Unlike) Endpoints
# =============================================================================

@router.post("/messages/{message_id}/like", response_model=schemas.ChatMessageOut)
def like_message(
    message_id: int,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Like a message (set react=True).
    Requires user_id in X-User-ID header or authorization token.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="User ID required. Provide X-User-ID header or authorization token.")
    
    # Verify message ownership - with better error logging
    if not crud.verify_message_ownership(db, message_id, current_user_id):
        # Get message and session for debugging
        msg = crud.get_chat_message_by_id(db, message_id)
        if msg:
            session = crud.get_chat_session_by_session_id(db, msg.session_id)
            if session:
                logger.warning(f"Ownership check failed: message {message_id} belongs to user {session.user_id}, but request from {current_user_id}")
            else:
                logger.warning(f"Session not found for message {message_id}")
        else:
            logger.warning(f"Message {message_id} not found")
        raise HTTPException(status_code=403, detail="You can only like your own messages.")
    
    # Update message to favourite
    update_data = schemas.ChatMessageUpdate(react=True)
    msg = crud.update_chat_message(db, message_id, update_data)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    
    return msg


@router.post("/messages/{message_id}/unlike", response_model=schemas.ChatMessageOut)
def unlike_message(
    message_id: int,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Unlike a message (set react=False).
    Requires user_id in X-User-ID header or authorization token.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="User ID required. Provide X-User-ID header or authorization token.")
    
    # Verify message ownership
    if not crud.verify_message_ownership(db, message_id, current_user_id):
        raise HTTPException(status_code=403, detail="You can only unlike your own messages.")
    
    # Update message to unfavourite
    update_data = schemas.ChatMessageUpdate(react=False)
    msg = crud.update_chat_message(db, message_id, update_data)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    
    return msg


@router.patch("/messages/{message_id}/favourite", response_model=schemas.ChatMessageOut)
def toggle_favourite(
    message_id: int,
    data: schemas.ChatMessageUpdate,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Update message favourite status (like/unlike).
    Requires user_id in X-User-ID header or authorization token.
    Only react field is updated.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="User ID required. Provide X-User-ID header or authorization token.")
    
    # Verify message ownership
    if not crud.verify_message_ownership(db, message_id, current_user_id):
        raise HTTPException(status_code=403, detail="You can only update your own messages.")
    
    # Only allow react update
    if data.react is None:
        raise HTTPException(status_code=400, detail="react field is required.")
    
    update_data = schemas.ChatMessageUpdate(react=data.react)
    msg = crud.update_chat_message(db, message_id, update_data)
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    
    return msg


@router.get("/favourites", response_model=list[schemas.ChatMessageOut])
def get_user_favourites(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Get all favourite messages for the current user (across all sessions).
    Requires user_id in X-User-ID header or authorization token.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="User ID required. Provide X-User-ID header or authorization token.")
    
    return crud.get_favourites_by_user(db, current_user_id, limit=limit)


# =============================================================================
# Session history (ChatGPT-style sidebar)
# =============================================================================

@router.get("/sessions/history")
def get_sessions_history(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Return sessions for the current user (exclude deleted), sorted latest first.
    Each session includes session_id, title, updated_at, created_at for sidebar display.
    Uses "anonymous" when X-User-ID is missing so sidebar works for unauthenticated users.
    """
    user_id = current_user_id or "anonymous"
    service = ChatService(db, embedding_model)
    return service.get_user_history(user_id, limit=limit)


@router.patch("/sessions/{session_id}/history")
def update_session_history_title(
    session_id: str,
    data: schemas.SessionHistoryTitleUpdate,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Rename chat title for sidebar. Saves to chat_sessions.history.title in database.
    Verifies session belongs to current user.
    """
    user_id = current_user_id or "anonymous"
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
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Return full conversation for a session: join user_queries + query_responses, order by time ASC.
    Verifies session belongs to current user. Uses "anonymous" when X-User-ID is missing.
    """
    user_id = current_user_id or "anonymous"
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
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Get favourite messages for a specific session.
    Requires user_id in X-User-ID header or authorization token.
    Verifies that the session belongs to the user.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="User ID required. Provide X-User-ID header or authorization token.")
    
    # Verify session ownership
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != current_user_id:
        raise HTTPException(status_code=403, detail="You can only access your own sessions.")
    
    return crud.get_chat_messages_by_session(db, session_id, favourites_only=True, limit=limit)


# =============================================================================
# Emoji Reaction Endpoints
# =============================================================================

@router.post("/react", response_model=schemas.ReactionOut)
def save_reaction(
    data: schemas.ReactionCreate,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Save or update a reaction for a message.
    If user already reacted → update reaction
    Else → insert new row
    
    Requires user_id in X-User-ID header or authorization token.
    Router delegates to service layer (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="User ID required. Provide X-User-ID header or authorization token.")
    
    # Use user_id from header (override payload user_id for security)
    user_id = current_user_id
    
    # Verify message ownership (user can only react to their own messages)
    if not crud.verify_message_ownership(db, data.message_id, user_id):
        raise HTTPException(status_code=403, detail="You can only react to your own messages.")
    
    # Delegate to service layer
    service = ChatService(db, embedding_model)
    reaction = service.save_reaction(user_id, data.message_id, data.reaction)
    
    return reaction


@router.get("/react/{message_id}", response_model=schemas.MessageReactionsResponse)
def get_reactions(
    message_id: int,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_id)
):
    """
    Get reaction summary for a message.
    Returns reaction counts grouped by emoji.
    
    Requires user_id in X-User-ID header or authorization token.
    Router delegates to service layer (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="User ID required. Provide X-User-ID header or authorization token.")
    
    # Verify message ownership
    if not crud.verify_message_ownership(db, message_id, current_user_id):
        raise HTTPException(status_code=403, detail="You can only view reactions for your own messages.")
    
    # Delegate to service layer
    service = ChatService(db, embedding_model)
    result = service.get_reactions_for_message(message_id)
    
    return result
