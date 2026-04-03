# src/followup_service/domain/followup_rewriter.py
import logging
from typing import Optional

from src.rag_service.infrastructure.mistral import call_mistral_chat
from src.shared.config import settings

logger = logging.getLogger("fintax")

class FollowupRewriter:
    """
    Rewrites a follow-up question so it becomes a standalone question 
    using the LLM service.
    """

    PROMPT_TEMPLATE = """SYSTEM ROLE: Context-Aware Conversational Assistant

You are an AI assistant integrated into a backend chat service that supports follow-up conversations. Your primary responsibility is to generate accurate answers while maintaining strict awareness of the conversation context.

The system provides you with the following inputs:

* Previous User Question
* Previous Assistant Answer
* Current User Question

Your task is to interpret the current question using the most recent conversation context when necessary.

---

CONTEXT PRIORITY RULES

1. Always analyze the **most recent user question and assistant answer** before generating a response.

2. If the current user question contains reference words such as:

   * it
   * its
   * this
   * that
   * they
   * them
   * types
   * benefits
   * example
   * how does it work
   * why is it used
   * who founded it
   * how is it calculated

   treat the question as a **follow-up question**.

FOLLOW-UP RESOLUTION PROCESS

Step 1: Identify the main subject discussed in the previous question and answer.
Step 2: Replace any reference words in the current question with the identified subject.
Step 3: Rewrite the follow-up question into a standalone question.

OUTPUT REQUIREMENTS:
* Provide a clear, accurate, and context-aware standalone question. 
* Return ONLY the rewritten question.

Conversation History (Previous Question and Answer):
{history}

Current User Question:
{question}"""

    @classmethod
    def rewrite(cls, history_text: str, current_question: str, plan_type: str | None = None) -> str:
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
        
        # Model: REWRITE_MODEL if set, else default chat model (Mistral API id, e.g. ministral-8b-2512)
        model_setting = getattr(settings, "REWRITE_MODEL", None) or settings.MISTRAL_MODEL
        model = str(model_setting).strip() if model_setting else str(settings.MISTRAL_MODEL)
        
        try:
            if settings.MISTRAL_ENABLED and settings.MISTRAL_API_KEY:
                response = call_mistral_chat(
                    prompt_text=prompt,
                    api_key=str(settings.MISTRAL_API_KEY),
                    model=model,
                    timeout=10
                )
            else:
                logger.warning("MISTRAL_API_KEY not configured for follow-up rewriting")
                return current_question
            rewritten = response.get("content", "").strip()
            if rewritten:
                return rewritten
        except Exception as e:
            logger.warning(f"Failed to rewrite follow-up question: {e}")
            
        return current_question
