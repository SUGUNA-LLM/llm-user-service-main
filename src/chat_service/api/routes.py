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
from src.shared.security import get_current_user_email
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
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

        if not current_user_id:
            raise HTTPException(
                status_code=401,
                detail="Authentication required. Use cookie or Authorization: Bearer token.",
            )

        # Session will be handled by ChatService._ensure_session() using get_or_create_active_session()
        # Frontend can optionally send session_id, but backend will use active session for user
        is_temporary = payload.get("is_temporary", False)
<<<<<<< HEAD
        # user_id = authenticated email (from JWT); payload user_id ignored for auth
        user_id = current_user_id
=======
        # user_id = authenticated email (from JWT) or anonymous; payload user_id ignored for auth
        user_id = current_user_id or "anonymous"
>>>>>>> e8b3a0c404b177984ca3356582fc23332a05a052
        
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Create a new session and return new session_id. Previous history is not removed (no soft delete).
    Router delegates to session_service; no DB logic here.
    """
    try:
        from src.auth_service.application.session_service import create_new_session

<<<<<<< HEAD
        if not current_user_id:
            raise HTTPException(
                status_code=401,
                detail="Authentication required. Use cookie or Authorization: Bearer token.",
            )

        new_session = create_new_session(db, current_user_id)
=======
        user_id = current_user_id or "anonymous"
        new_session = create_new_session(db, user_id)
>>>>>>> e8b3a0c404b177984ca3356582fc23332a05a052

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
# Favourites (messages with react != "no_react")
# =============================================================================

@router.get("/favourites", response_model=list[schemas.ChatMessageOut])
def get_user_favourites(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Get all favourite messages for the current user (across all sessions).
    Requires user_id in X-User-ID header or authorization token.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    
    return crud.get_favourites_by_user(db, current_user_id, limit=limit)


# =============================================================================
# Session history (ChatGPT-style sidebar)
# =============================================================================

@router.get("/sessions/history")
def get_sessions_history(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return sessions for the current user (exclude deleted), sorted latest first.
    Each session includes session_id, title, updated_at, created_at for sidebar display.
<<<<<<< HEAD
    Requires authenticated user (JWT email as user_id).
    """
    if not current_user_id:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )
    user_id = current_user_id
=======
    Uses "anonymous" when X-User-ID is missing so sidebar works for unauthenticated users.
    """
    user_id = current_user_id or "anonymous"
>>>>>>> e8b3a0c404b177984ca3356582fc23332a05a052
    service = ChatService(db, embedding_model)
    return service.get_user_history(user_id, limit=limit)


@router.patch("/sessions/{session_id}/history")
def update_session_history_title(
    session_id: str,
    data: schemas.SessionHistoryTitleUpdate,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Rename chat title for sidebar. Saves to chat_sessions.history.title in database.
    Verifies session belongs to current user.
    """
<<<<<<< HEAD
    if not current_user_id:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )
    user_id = current_user_id
=======
    user_id = current_user_id or "anonymous"
>>>>>>> e8b3a0c404b177984ca3356582fc23332a05a052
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return full conversation for a session: join user_queries + query_responses, order by time ASC.
<<<<<<< HEAD
    Verifies session belongs to current user.
    """
    if not current_user_id:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )
    user_id = current_user_id
=======
    Verifies session belongs to current user. Uses "anonymous" when X-User-ID is missing.
    """
    user_id = current_user_id or "anonymous"
>>>>>>> e8b3a0c404b177984ca3356582fc23332a05a052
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Get favourite messages for a specific session.
    Requires authentication (cookie or Authorization: Bearer).
    Verifies that the session belongs to the user.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    
    # Verify session ownership
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != current_user_id:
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Edit user question and regenerate answer. Updates same user_queries and query_responses rows;
    chat_messages links unchanged. Router delegates to service (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")
    service = ChatService(db, embedding_model)
    service.edit_query(data.query_id, data.new_text.strip(), current_user_id)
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Regenerate answer for the same question (no edit). Updates existing query_responses row;
    chat_messages and user_queries unchanged. Router delegates to service (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")
    # Verify query belongs to user's session
    query_row = crud.get_query_by_id(db, data.query_id)
    if not query_row:
        raise HTTPException(status_code=404, detail="Query not found")
    session = crud.get_chat_session_by_session_id(db, query_row.session_id or "")
    if not session or session.user_id != current_user_id:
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
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Set the single emoji reaction for a message. Only for messages in the user's session.
    Empty emoji → store "no_react". Router delegates to service (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    if not crud.verify_message_ownership(db, data.message_id, current_user_id):
        raise HTTPException(status_code=403, detail="You can only react to your own messages.")
    service = ChatService(db, embedding_model)
    return service.set_message_reaction(data.message_id, current_user_id, data.emoji)


@router.get("/chat/react/{message_id}", response_model=schemas.ReactGetResponse)
def get_reaction(
    message_id: int,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return the stored emoji for the message (or "no_react").
    Router delegates to service (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    if not crud.verify_message_ownership(db, message_id, current_user_id):
        raise HTTPException(status_code=403, detail="You can only view reactions for your own messages.")
    service = ChatService(db, embedding_model)
    emoji = service.get_message_reaction(message_id)
    return schemas.ReactGetResponse(emoji=emoji)
