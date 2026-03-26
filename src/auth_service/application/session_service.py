import uuid
import logging
from typing import Any, Tuple
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from src.db_service.models import Session as SessionModel, ChatSession
from src.subscription_service.constants import TIER_CONFIG

logger = logging.getLogger("fintax")


def create_temporary_session(db: Session, user_id: str) -> ChatSession:
    """Create a new temporary chat session and commit."""

    session_id = f"tmp-{datetime.utcnow().strftime('%d%m%Y')}-{uuid.uuid4().hex[:8]}"

    chat_session = ChatSession(
        user_id=user_id,
        session_id=session_id,
        is_temporary=True,  # ⭐ IMPORTANT
    )

    db.add(chat_session)
    db.commit()
    db.refresh(chat_session)

    return chat_session


def get_or_create_session(
    db: Session,
    user_id: str,
    session_id: str | None = None,
) -> Tuple[ChatSession, bool]:
    """
    Get existing ChatSession by session_id, or create new one. Returns (session, created).
    If session_id is None, generates a new one. Commits when creating.
    Updates user_id if session exists with "anonymous" and new user_id is provided.
    """
    if session_id:
        existing = db.query(ChatSession).filter(
            ChatSession.session_id == session_id,
        ).first()
        if existing:
            # Update user_id if it was "anonymous" and we have a real user_id
            if existing.user_id == "anonymous" and user_id != "anonymous":
                existing.user_id = user_id
                db.commit()
                db.refresh(existing)
            return existing, False
    sid = session_id or f"{datetime.utcnow().strftime('%d%m%Y')}-{uuid.uuid4().hex[:8]}"
    chat_session = ChatSession(
        user_id=user_id,
        session_id=sid,
    )
    db.add(chat_session)
    db.commit()
    db.refresh(chat_session)
    return chat_session, True


def ensure_session_exists(db: Session, user_id: str) -> ChatSession:
    """
    If no active session for user → create one. Otherwise return existing.
    Used by chat flow so first message creates a history entry.
    """
    return get_or_create_active_session(db, user_id)


def get_session_for_user(db: Session, session_id: str, user_id: str) -> ChatSession | None:
    """
    Return ChatSession if it exists and belongs to the user. Otherwise None.
    Used for Fintax-style continuation: frontend sends session_id; backend validates ownership.
    """
    session = db.query(ChatSession).filter(
        ChatSession.session_id == session_id,
        ChatSession.user_id == user_id,
    ).first()
    return session


def get_or_create_active_session(db: Session, user_id: str) -> ChatSession:
    """
    Always create a NEW session.
    Previous sessions remain in history.
    Used for "New Chat" or login landing.
    """

    session_id = f"{datetime.utcnow().strftime('%d%m%Y')}-{uuid.uuid4().hex[:8]}"

    chat_session = ChatSession(
        user_id=user_id,
        session_id=session_id,
    )

    db.add(chat_session)
    db.commit()
    db.refresh(chat_session)

    return chat_session


def close_session(db: Session, session_id: str) -> bool:
    """
    Close (hard delete) a session.
    
    Args:
        db: Database session
        session_id: Session identifier to close
        
    Returns:
        bool: True if session was found and deleted, False otherwise
    """
    session = (
        db.query(ChatSession)
        .filter(ChatSession.session_id == session_id)
        .first()
    )
    
    if not session:
        logger.warning(f"Session {session_id} not found")
        return False
    
    db.delete(session)
    db.commit()
    logger.info(f"Session {session_id} closed successfully")
    return True


def close_current_and_create_new_session(db: Session, user_id: str) -> ChatSession:
    """
    Close the current active session for the user (if any), then create and return a new one.
    """
    active = (
        db.query(ChatSession)
        .filter(ChatSession.user_id == user_id)
        .order_by(ChatSession.updated_at.desc())
        .first()
    )
    if active:
        close_session(db, active.session_id)
    return get_or_create_active_session(db, user_id)


def create_new_session(db: Session, user_id: str) -> ChatSession:
    """
    Create a new chat session without closing any previous one.
    Previous chats stay in history (sidebar). Used by "New Chat" when history must not be removed.
    """
    session_id = f"{datetime.utcnow().strftime('%d%m%Y')}-{uuid.uuid4().hex[:8]}"
    chat_session = ChatSession(
        user_id=user_id,
        session_id=session_id,
    )
    db.add(chat_session)
    db.commit()
    db.refresh(chat_session)
    return chat_session


def enforce_session_limits(
    db: Session,
    *,
    user_id: str,
    plan_type: str,
    max_sessions: int | None = None,
    retention_days: int,
) -> dict[str, Any]:
    """
    Enforce retention + max sessions for a user.

    Priority:
      Step 1) retention cleanup (non-enterprise only)
      Step 2) session limit enforcement (non-enterprise only)
    """
    plan = (plan_type or "free").strip().lower()

    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])
    cfg_max_sessions = cfg.get("max_sessions", -1)
    cfg_history_days = cfg.get("history_days", -1)
    # Enterprise: no retention deletion and no session cap deletion
    if int(cfg_max_sessions) == -1 and int(cfg_history_days) == -1:
        return {"status": "skipped", "deleted_sessions": 0}

    deleted_sessions = 0

    # Step 1: retention cleanup (use TIER_CONFIG history_days; ignore caller-provided retention_days)
    try:
        eff_days = int(cfg_history_days)
    except Exception:
        eff_days = 0
    if eff_days and int(eff_days) > 0:
        # Protect latest non-temporary session from deletion (critical safety rule).
        latest = (
            db.query(ChatSession.session_id)
            .filter(ChatSession.user_id == user_id, ChatSession.is_temporary.is_(False))
            .order_by(ChatSession.updated_at.desc(), ChatSession.created_at.desc())
            .first()
        )
        latest_session_id = latest[0] if latest else None

        cutoff = datetime.utcnow() - timedelta(days=int(eff_days))
        q = (
            db.query(ChatSession.session_id)
            .filter(
                ChatSession.user_id == user_id,
                ChatSession.is_temporary.is_(False),
                ChatSession.created_at < cutoff,
            )
            .order_by(ChatSession.created_at.asc())
        )
        if latest_session_id:
            q = q.filter(ChatSession.session_id != latest_session_id)
        old = q.all()
        if old:
            from src.db_service import crud

            for (sid,) in old:
                try:
                    deleted_sessions += int(crud.delete_chat_session_cascade(db, sid) or 0)
                except Exception as e:
                    logger.warning("Retention delete failed for %s: %s", sid, e, exc_info=True)

    # Step 2: max sessions enforcement (delete oldest until under limit)
    # Source of truth: TIER_CONFIG (ignore hardcoded defaults)
    try:
        max_s = int(cfg_max_sessions)
    except Exception:
        max_s = 0

    if max_s > 0:
        current = (
            db.query(ChatSession.session_id)
            .filter(ChatSession.user_id == user_id, ChatSession.is_temporary.is_(False))
            .order_by(ChatSession.created_at.asc())
            .all()
        )
        if len(current) > max_s:
            from src.db_service import crud

            to_delete = len(current) - max_s
            for i in range(max(0, to_delete)):
                sid = current[i][0]
                try:
                    deleted_sessions += int(crud.delete_chat_session_cascade(db, sid) or 0)
                except Exception as e:
                    logger.warning("Session limit delete failed for %s: %s", sid, e, exc_info=True)

    if deleted_sessions > 0:
        return {"status": "success", "deleted_sessions": deleted_sessions}

    return {"status": "no_action", "deleted_sessions": 0}


def enforce_retention_cleanup(
    db: Session,
    *,
    user_id: str,
    plan_type: str,
    retention_days: int,
) -> dict[str, Any]:
    """
    Production retention cleanup (standalone, spec-compliant).

    - FREE: 30 days
    - PRO: 365 days
    - ENTERPRISE: skip (no deletion)
    """
    plan = (plan_type or "free").strip().lower()
    if plan == "enterprise":
        return {"status": "skipped", "message": "Enterprise plan - no retention applied"}

    try:
        days = int(retention_days)
    except Exception:
        days = 0
    if days <= 0:
        return {"status": "no_action", "message": "No sessions to clean"}

    # Latest non-temporary session must never be deleted.
    latest = (
        db.query(ChatSession.session_id)
        .filter(ChatSession.user_id == user_id, ChatSession.is_temporary.is_(False))
        .order_by(ChatSession.updated_at.desc(), ChatSession.created_at.desc())
        .first()
    )
    latest_session_id = latest[0] if latest else None

    cutoff = datetime.utcnow() - timedelta(days=days)
    q = (
        db.query(ChatSession.session_id)
        .filter(
            ChatSession.user_id == user_id,
            ChatSession.is_temporary.is_(False),
            ChatSession.created_at < cutoff,
        )
        .order_by(ChatSession.created_at.asc())
    )
    if latest_session_id:
        q = q.filter(ChatSession.session_id != latest_session_id)

    old = q.all()
    if not old:
        return {"status": "no_action", "message": "No sessions to clean"}

    from src.db_service import crud

    deleted_sessions = 0
    for (sid,) in old:
        try:
            deleted_sessions += int(crud.delete_chat_session_cascade(db, sid) or 0)
        except Exception as e:
            logger.warning("Retention delete failed for %s: %s", sid, e, exc_info=True)

    if deleted_sessions > 0:
        return {
            "status": "success",
            "deleted_sessions": deleted_sessions,
            "message": "Old sessions cleaned successfully",
        }
    return {"status": "no_action", "message": "No sessions to clean"}


def track_session(db: Session, session_id: str) -> SessionModel:
    """Track or create a session and update its activity. Increments query_count for each call."""
    if not session_id:
        return None
    
    try:
        # Query for existing session
        session = db.query(SessionModel).filter(SessionModel.session_id == session_id).first()
        
        if not session:
            # Create new session with query_count = 1 (first query)
            session = SessionModel(
                session_id=session_id,
                created_at=datetime.utcnow(),
                last_activity_at=datetime.utcnow(),
                query_count=1
            )
            db.add(session)
            db.flush()  # Flush to get the ID
        else:
            # Update existing session - ALWAYS increment query count
            session.last_activity_at = datetime.utcnow()
            # Get current count and increment by 1
            current_count = int(session.query_count) if session.query_count is not None else 0
            session.query_count = current_count + 1
        
        # Commit the changes
        db.commit()
        # Refresh to get the latest data
        db.refresh(session)
        
        return session
    except Exception as e:
        db.rollback()
        import logging
        logger = logging.getLogger("fintax")
        logger.error(f"Error tracking session {session_id}: {e}", exc_info=True)
        # Don't raise, just log the error to prevent breaking the request
        return None

