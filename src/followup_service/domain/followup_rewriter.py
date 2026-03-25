class FollowupRewriter:
    """
    Rewrites a follow-up question so it becomes a standalone question 
    using the LLM service.
    """

    PROMPT_TEMPLATE = """You are a query rewriting assistant.

Your job is to rewrite the user query ONLY if it is a follow-up.

RULES:

1. If the query is already clear (e.g., "what is gst"):
   → DO NOT modify it

2. If the query is a follow-up (e.g., "tell me more", "eligibility"):
   → Rewrite it using conversation context

3. Keep the rewritten query:
   - SHORT
   - PRECISE
   - WITHOUT adding new information

4. DO NOT:
   - Add extra topics
   - Expand scope
   - Assume details not mentioned
   - Specifically, if the user asks for "types" after a broad topic, rewrite it as the types of THAT topic.

EXAMPLES:

Input: what is gst  
Output: what is gst  

Input: tell me more  
Output: explain more about GST  

Input: types  
Output: What are the types of GST?  

CONVERSATION HISTORY:
{history}

USER QUERY:
{question}
"""

    @classmethod
    def rewrite(cls, history_text: str, current_question: str) -> str:
        if not history_text:
            return current_question

        prompt = cls.PROMPT_TEMPLATE.format(
            history=history_text,
            question=current_question,
        )

        model_setting = getattr(settings, "REWRITE_MODEL", settings.OPENROUTER_MODEL)
        model = str(model_setting) if model_setting else str(settings.OPENROUTER_MODEL)

        try:
            if settings.OPENROUTER_API_KEY:
                response = call_openrouter_chat(
                    prompt_text=prompt,
                    api_key=str(settings.OPENROUTER_API_KEY),
                    model=model,
                    timeout=10
                )
            elif settings.MISTRAL_ENABLED and settings.MISTRAL_API_KEY:
                model = settings.MISTRAL_MODEL
                response = call_mistral_chat(
                    prompt_text=prompt,
                    api_key=str(settings.MISTRAL_API_KEY),
                    model=model,
                    timeout=10
                )
            else:
                logger.warning("No LLM API keys configured for follow-up rewriting")
                return current_question

            rewritten = response.get("content", "").strip()
            if rewritten:
                return rewritten

        except Exception as e:
            logger.warning(f"Failed to rewrite follow-up question: {e}")

        return current_question