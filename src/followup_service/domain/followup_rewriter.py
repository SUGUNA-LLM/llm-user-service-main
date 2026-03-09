# src/followup_service/domain/followup_rewriter.py
import logging
from typing import Optional

from src.rag_service.infrastructure.openrouter import call_openrouter_chat
from src.shared.config import settings

logger = logging.getLogger("fintax")

class FollowupRewriter:
    """
    Rewrites a follow-up question so it becomes a standalone question 
    using the LLM service.
    """

    PROMPT_TEMPLATE = """You are an AI assistant helping rewrite follow-up questions.

Conversation History:
{history}

Current Question:
{question}

Rewrite the question so that it becomes a standalone question
that can be understood without previous conversation context.

Return only the rewritten question."""

    @classmethod
    def rewrite(cls, history_text: str, current_question: str) -> str:
        """
        Rewrites the question using the configured LLM. If the LLM call fails
        or history is missing, returns the original question.
        """
        if not history_text:
            return current_question
            
        prompt = cls.PROMPT_TEMPLATE.format(
            history=history_text, 
            question=current_question
        )
        
        # The rewrite model can be customized via REWRITE_MODEL, or default to OPENROUTER_MODEL
        model_setting = getattr(settings, "REWRITE_MODEL", settings.OPENROUTER_MODEL)
        model = str(model_setting) if model_setting else str(settings.OPENROUTER_MODEL)
        
        try:
            response = call_openrouter_chat(
                prompt_text=prompt,
                api_key=str(settings.OPENROUTER_API_KEY),
                model=model,
                # Shorter timeout since this is a quick preprocessing step
                timeout=10 
            )
            rewritten = response.get("content", "").strip()
            if rewritten:
                return rewritten
        except Exception as e:
            logger.warning(f"Failed to rewrite follow-up question: {e}")
            
        return current_question
