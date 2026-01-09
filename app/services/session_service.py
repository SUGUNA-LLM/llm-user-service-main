from sqlalchemy.orm import Session
from datetime import datetime
from app.models import Session as SessionModel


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

