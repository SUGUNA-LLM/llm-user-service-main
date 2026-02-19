from sqlalchemy.orm import Session
from . import models
from src.shared import schemas
from datetime import datetime, timedelta
from sqlalchemy import desc
from typing import List, Optional


# =============================================================================
# UserQuery
# =============================================================================

def create_query(db: Session, query: schemas.QueryCreate):
    """Create a new user query."""
    query_text = query.get_question_text() if hasattr(query, "get_question_text") else (query.query_text or query.question or "")
    db_query = models.UserQuery(
        query_text=query_text,
        user_id=query.user_id,
        session_id=query.session_id,
        is_temporary=query.is_temporary if query.is_temporary is not None else False,
        language=query.language,
        query_metadata=query.query_metadata,
    )
    db.add(db_query)
    db.commit()
    db.refresh(db_query)
    return db_query


def get_recent_queries(db: Session, hours: int = 24, limit: int = 100):
    cutoff_time = datetime.utcnow() - timedelta(hours=hours)
    return (
        db.query(models.UserQuery)
        .filter(models.UserQuery.created_at >= cutoff_time)
        .order_by(desc(models.UserQuery.created_at))
        .limit(limit)
        .all()
    )


def search_queries(db: Session, search_term: str, limit: int = 50):
    return (
        db.query(models.UserQuery)
        .filter(models.UserQuery.query_text.ilike(f"%{search_term}%"))
        .limit(limit)
        .all()
    )


def get_query_by_id(db: Session, query_id: int) -> Optional[models.UserQuery]:
    return db.query(models.UserQuery).filter(models.UserQuery.id == query_id).first()


# =============================================================================
# QueryResponse
# =============================================================================

def create_response(db: Session, response: schemas.ResponseCreate):
    """Create a new query response."""
    metadata = response.response_metadata or {}
    if response.prompt_tokens is not None or response.completion_tokens is not None:
        metadata.setdefault("prompt_tokens", response.prompt_tokens or 0)
        metadata.setdefault("completion_tokens", response.completion_tokens or 0)
        metadata.setdefault("total_tokens", response.total_tokens or ((response.prompt_tokens or 0) + (response.completion_tokens or 0)))
    db_response = models.QueryResponse(
        query_id=response.query_id,
        response_text=response.response_text,
        retrieved_context_ids=response.retrieved_context_ids,
        llm_model=response.llm_model,
        latency_ms=response.latency_ms,
        response_metadata=metadata,
        tags=response.tags,
        language_response=response.language_response,
    )
    db.add(db_response)
    db.commit()
    db.refresh(db_response)
    return db_response


def get_response_by_id(db: Session, response_id: int) -> Optional[models.QueryResponse]:
    return db.query(models.QueryResponse).filter(models.QueryResponse.id == response_id).first()


# =============================================================================
# ChatSession (Phase 2)
# =============================================================================

def create_chat_session(db: Session, data: schemas.ChatSessionCreate, session_id: Optional[str] = None) -> models.ChatSession:
    session_id = session_id or data.session_id
    if not session_id:
        import uuid
        session_id = str(uuid.uuid4())
    chat_session = models.ChatSession(
        user_id=data.user_id,
        session_id=session_id,
        is_temporary=data.is_temporary,
    )
    db.add(chat_session)
    db.commit()
    db.refresh(chat_session)
    return chat_session


def get_chat_session_by_session_id(db: Session, session_id: str) -> Optional[models.ChatSession]:
    return (
        db.query(models.ChatSession)
        .filter(models.ChatSession.session_id == session_id, models.ChatSession.is_deleted == False)
        .first()
    )


def get_chat_sessions_by_user(db: Session, user_id: str, limit: int = 100) -> List[models.ChatSession]:
    return (
        db.query(models.ChatSession)
        .filter(models.ChatSession.user_id == user_id, models.ChatSession.is_deleted == False)
        .order_by(desc(models.ChatSession.updated_at))
        .limit(limit)
        .all()
    )


def update_chat_session(db: Session, session_id: str, data: schemas.ChatSessionUpdate) -> Optional[models.ChatSession]:
    chat = get_chat_session_by_session_id(db, session_id)
    if not chat:
        return None
    if data.is_temporary is not None:
        chat.is_temporary = data.is_temporary
    db.commit()
    db.refresh(chat)
    return chat


def delete_chat_session(db: Session, session_id: str) -> bool:
    chat = get_chat_session_by_session_id(db, session_id)
    if not chat:
        return False
    db.delete(chat)
    db.commit()
    return True


# =============================================================================
# ChatMessage (Phase 2)
# =============================================================================

def create_chat_message(db: Session, data: schemas.ChatMessageCreate) -> models.ChatMessage:
    msg = models.ChatMessage(
        session_id=data.session_id,
        query_id=data.query_id,
        response_id=data.response_id,
        is_favourite=data.is_favourite,
        tags=data.tags,
        feedback=data.feedback,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def get_chat_message_by_id(db: Session, message_id: int) -> Optional[models.ChatMessage]:
    return db.query(models.ChatMessage).filter(models.ChatMessage.id == message_id).first()


def get_chat_messages_by_session(db: Session, session_id: str, favourites_only: bool = False, limit: int = 100) -> List[models.ChatMessage]:
    q = db.query(models.ChatMessage).filter(models.ChatMessage.session_id == session_id)
    if favourites_only:
        q = q.filter(models.ChatMessage.is_favourite == True)
    return q.order_by(desc(models.ChatMessage.created_at)).limit(limit).all()


def get_favourites_by_user(db: Session, user_id: str, limit: int = 100) -> List[models.ChatMessage]:
    """Get all favourite messages for a user (across sessions)."""
    return (
        db.query(models.ChatMessage)
        .join(models.ChatSession, models.ChatMessage.session_id == models.ChatSession.session_id)
        .filter(models.ChatSession.user_id == user_id, models.ChatSession.is_deleted == False)
        .filter(models.ChatMessage.is_favourite == True)
        .order_by(desc(models.ChatMessage.created_at))
        .limit(limit)
        .all()
    )


def verify_message_ownership(db: Session, message_id: int, user_id: str) -> bool:
    """Verify that a message belongs to a specific user."""
    msg = get_chat_message_by_id(db, message_id)
    if not msg:
        return False
    # Get the session to check user_id
    session = get_chat_session_by_session_id(db, msg.session_id)
    if not session:
        return False
    # Compare user_ids (handle case where session might have "anonymous" but user_id matches)
    # If session user_id is "anonymous", allow if user_id also matches or if it's a new user
    if session.user_id == "anonymous" and user_id != "anonymous":
        # Update session with actual user_id for future requests
        try:
            session.user_id = user_id
            db.commit()
            db.refresh(session)
            return True
        except Exception:
            db.rollback()
            return False
    return session.user_id == user_id


def update_chat_message(db: Session, message_id: int, data: schemas.ChatMessageUpdate) -> Optional[models.ChatMessage]:
    msg = get_chat_message_by_id(db, message_id)
    if not msg:
        return None
    if data.is_favourite is not None:
        msg.is_favourite = data.is_favourite
    if data.tags is not None:
        msg.tags = data.tags
    if data.feedback is not None:
        msg.feedback = data.feedback
    db.commit()
    db.refresh(msg)
    return msg


def delete_chat_message(db: Session, message_id: int) -> bool:
    msg = get_chat_message_by_id(db, message_id)
    if not msg:
        return False
    db.delete(msg)
    db.commit()
    return True


# =============================================================================
# Subscription (Phase 2)
# =============================================================================

def create_subscription(db: Session, data: schemas.SubscriptionCreate) -> models.Subscription:
    sub = models.Subscription(
        user_id=data.user_id,
        plan_type=data.plan_type,
        features=data.features,
        usage_limits=data.usage_limits,
        expires_at=data.expires_at,
    )
    db.add(sub)
    db.commit()
    db.refresh(sub)
    return sub


def get_subscription_by_user(db: Session, user_id: str) -> Optional[models.Subscription]:
    return db.query(models.Subscription).filter(models.Subscription.user_id == user_id).first()


def update_subscription(db: Session, user_id: str, data: schemas.SubscriptionUpdate) -> Optional[models.Subscription]:
    sub = get_subscription_by_user(db, user_id)
    if not sub:
        return None
    if data.plan_type is not None:
        sub.plan_type = data.plan_type
    if data.features is not None:
        sub.features = data.features
    if data.usage_limits is not None:
        sub.usage_limits = data.usage_limits
    if data.expires_at is not None:
        sub.expires_at = data.expires_at
    db.commit()
    db.refresh(sub)
    return sub


def delete_subscription(db: Session, user_id: str) -> bool:
    sub = get_subscription_by_user(db, user_id)
    if not sub:
        return False
    db.delete(sub)
    db.commit()
    return True


# =============================================================================
# FileUpload (Phase 2)
# =============================================================================

def create_file_upload(db: Session, data: schemas.FileUploadCreate) -> models.FileUpload:
    fu = models.FileUpload(
        user_id=data.user_id,
        session_id=data.session_id,
        file_path=data.file_path,
        file_type=data.file_type,
        folder_assignment=data.folder_assignment,
        tags=data.tags,
    )
    db.add(fu)
    db.commit()
    db.refresh(fu)
    return fu


def get_file_upload_by_id(db: Session, file_id: int) -> Optional[models.FileUpload]:
    return db.query(models.FileUpload).filter(models.FileUpload.id == file_id).first()


def get_file_uploads_by_user(db: Session, user_id: str, session_id: Optional[str] = None, folder: Optional[str] = None, limit: int = 100) -> List[models.FileUpload]:
    q = db.query(models.FileUpload).filter(models.FileUpload.user_id == user_id)
    if session_id is not None:
        q = q.filter(models.FileUpload.session_id == session_id)
    if folder is not None:
        q = q.filter(models.FileUpload.folder_assignment == folder)
    return q.order_by(desc(models.FileUpload.uploaded_at)).limit(limit).all()


def update_file_upload(db: Session, file_id: int, data: schemas.FileUploadUpdate) -> Optional[models.FileUpload]:
    fu = get_file_upload_by_id(db, file_id)
    if not fu:
        return None
    if data.folder_assignment is not None:
        fu.folder_assignment = data.folder_assignment
    if data.tags is not None:
        fu.tags = data.tags
    db.commit()
    db.refresh(fu)
    return fu


def delete_file_upload(db: Session, file_id: int) -> bool:
    fu = get_file_upload_by_id(db, file_id)
    if not fu:
        return False
    db.delete(fu)
    db.commit()
    return True

