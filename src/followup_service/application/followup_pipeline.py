# src/followup_service/application/followup_pipeline.py
import logging
from sqlalchemy.orm import Session

from ..domain.followup_detector import FollowupDetector
from ..domain.followup_rewriter import FollowupRewriter
from ..infrastructure.history_repository import HistoryRepository

logger = logging.getLogger("fintax")

class FollowupPipeline:
    """
    Orchestrates the follow-up rewriting process by coordinating the detector, 
    history repository, and LLM rewriter.
    """

    @classmethod
    def process(cls, db: Session, session_id: str, question: str) -> tuple[str, bool]:
        """
        Executes the follow-up rewriting pipeline.
        
        Args:
            db: SQLAlchemy Session
            session_id: The session ID indicating the conversation thread context
            question: The user's input question
            
        Returns:
            A tuple of (rewritten_question: str, is_followup: bool)
        """
        if not question or not session_id:
            return question, False
            
        # 1. Fetch the last query to improve detection precision
        prev_query = HistoryRepository.get_last_query(db, session_id)
        
        # 2. Detect if it's a follow-up (using prev_query for entity-overlap)
        is_followup = FollowupDetector.is_followup(question, previous_query=prev_query)
        if not is_followup:
            return question, False
            
        # 2. Extract conversation history
        # (Only fetch if it is indeed a follow-up to save overhead)
        try:
            history = HistoryRepository.get_history_text(db, session_id, limit=3)
            if not history:
                return question, True  # Follow-up detected but no history available
        except Exception as e:
            logger.error(f"Failed to fetch interaction history: {e}")
            return question, True
            
        # 3. Rewrite using history context
        rewritten = FollowupRewriter.rewrite(history, question)
        
        # 4. Return result
        return rewritten, True
