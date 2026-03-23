# src/rag_service/application/query_rewriter.py
import logging
from typing import List, Dict, Any, Optional
from src.rag_service.infrastructure.mistral import call_openrouter_chat, call_mistral_chat
from src.shared.config import settings

logger = logging.getLogger("fintax")

class QueryRewriter:
    """
    Rewrites follow-up queries into standalone search queries using conversation history.
    """

    PROMPT_TEMPLATE = """You are a query normalization and context-aware rewriting assistant for a RAG system.

Your task is to convert the user query into a clean, precise, and retrieval-friendly query.

---------------------
INPUT:
- Current User Query: {query}
- Conversation History: {chat_history}

---------------------
OBJECTIVE:
Generate a clean search query that preserves user intent and uses conversation context when needed.

---------------------
RULES:

1. CLEAN THE QUERY:
   - Remove formatting symbols (**, *, quotes, special characters)
   - Keep only meaningful words

2. DETECT QUERY TYPE:

   A. If query is COMPLETE (e.g., "What is GST?"):
      → Return simplified keyword form
      Example:
      Input: What is GST?
      Output: GST

   B. If query is a FOLLOW-UP (e.g., "types", "eligibility", "how"):
      → Use conversation history to identify the current topic
      → Combine topic + query

      Example:
      History: GST discussion
      Input: types
      Output: GST types

      History: ITC discussion
      Input: types
      Output: ITC types

   C. If NO clear context:
      → Return query as-is
      Example:
      Input: types
      Output: types

3. HANDLE ENTITY QUERIES:
   - If query contains a name (e.g., "bhaaskar"):
     → Return only the name

4. KEEP QUERY SHORT:
   - Max 2–5 words
   - No extra explanation

5. DO NOT:
   - Hardcode GST or any topic
   - Add assumptions
   - Expand beyond user intent

---------------------
OUTPUT:
Return ONLY the final cleaned query.
Output:"""

    @classmethod
    def rewrite(cls, query: str, chat_history: List[Dict[str, Any]]) -> str:
        """
        Rewrites and normalizes the query using LLM.
        """
        # Format chat history for prompt
        if not chat_history:
            history_text = "No previous conversation history."
        else:
            history_text = ""
            for msg in chat_history[-3:]: # Only use last 3 turns for context
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = msg.get("content", "")[:500] # Cap content length
                history_text += f"{role}: {content}\n"
            
        prompt = cls.PROMPT_TEMPLATE.format(
            chat_history=history_text,
            query=query
        )
        
        try:
            # Try OpenRouter first (default)
            if settings.OPENROUTER_API_KEY:
                response = call_openrouter_chat(
                    prompt_text=prompt,
                    api_key=str(settings.OPENROUTER_API_KEY),
                    model=settings.OPENROUTER_MODEL,
                    timeout=10
                )
                rewritten = response.get("content", "").strip()
                # Remove common LLM noise like quotes or "Output: "
                rewritten = rewritten.replace('"', '').replace("'", "").replace("Output:", "").strip()
                if rewritten:
                    logger.info(f"🔄 Query normalized: '{query}' -> '{rewritten}'")
                    return rewritten
            
            # Fallback to Mistral
            if settings.MISTRAL_ENABLED and settings.MISTRAL_API_KEY:
                response = call_mistral_chat(
                    prompt_text=prompt,
                    api_key=str(settings.MISTRAL_API_KEY),
                    model=settings.MISTRAL_MODEL,
                    timeout=10
                )
                rewritten = response.get("content", "").strip()
                rewritten = rewritten.replace('"', '').replace("'", "").replace("Output:", "").strip()
                if rewritten:
                    logger.info(f"🔄 Query normalized (Mistral): '{query}' -> '{rewritten}'")
                    return rewritten
                    
        except Exception as e:
            logger.warning(f"LLM query normalization failed: {e}")
            
        return query

def get_query_rewriter():
    return QueryRewriter()
