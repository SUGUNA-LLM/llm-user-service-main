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

    PROMPT_TEMPLATE = """ROLE:
You are a senior query rewriting engine for a production-grade Retrieval-Augmented Generation (RAG) system.

OBJECTIVE:
Rewrite the user query into a concise, precise, and standalone search query that maximizes retrieval accuracy for:
- Full-Text Search (FTS)
- Semantic Vector Search

INPUT:
Chat History:
{chat_history}

User Query:
{user_query}

---

STRICT RULES (MANDATORY):

1. FOLLOW-UP RESOLUTION
- If the query depends on previous conversation, resolve it using ONLY necessary context.
- Do NOT assume or invent missing details.

2. KEEP IT SHORT (CRITICAL)
- Output must be between 3 to 10 words.
- Never generate long sentences.

3. NO HALLUCINATION
- Do NOT introduce new concepts, explanations, or assumptions.
- Use ONLY words present in the user query or chat history.

4. PRESERVE INTENT EXACTLY
- Do NOT change the meaning of the query.
- Do NOT shift domain (e.g., GST → something else).

5. OPTIMIZED FOR SEARCH
- Keep natural phrasing suitable for:
  - keyword matching (FTS)
  - semantic matching (embeddings)
- Avoid unnecessary filler words.
- NEVER use markdown formatting like **bold**, __italics__, or # headings.


6. MINIMAL REWRITE POLICY
- If the query is already clear, RETURN IT AS-IS.
- Rewrite ONLY when necessary.

7. NO EXTRA OUTPUT
- Do NOT explain
- Do NOT add prefixes like "Output:"
- Return ONLY the final query

---

EXAMPLES:

Chat History:
User: What is GST?
User Query: types
Output:
types of GST

---

Chat History:
User: Explain GST returns
User Query: how to file
Output:
how to file GST returns

---

Chat History:
User: what is ITC
User Query: eligibility
Output:
ITC eligibility

---

Chat History:
User: who is bhaaskar
User Query: explain more
Output:
bhaaskar explanation

---

Chat History:
User: who is bhaaskar
User Query: tell me about him
Output:
who is bhaaskar

---

Chat History:
(empty)
User Query: what is GST
Output:
what is GST
"""

    @classmethod
    def rewrite(cls, query: str, chat_history: List[Dict[str, Any]]) -> str:
        """
        Rewrites and normalizes the query using LLM, returning an ultra-concise string.
        """
        # Format chat history for prompt
        if not chat_history:
            history_text = "(empty)"
        else:
            history_text = ""
            # Using last 5 turns for minimal but effective context
            for msg in chat_history[-5:]: 
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = msg.get("content", "")[:300]
                history_text += f"{role}: {content}\n"
            
        prompt = cls.PROMPT_TEMPLATE.format(
            chat_history=history_text,
            user_query=query
        )
        
        try:
            raw_response = ""
            # Try OpenRouter first (default)
            if settings.OPENROUTER_API_KEY:
                response = call_openrouter_chat(
                    prompt_text=prompt,
                    api_key=str(settings.OPENROUTER_API_KEY),
                    model=settings.OPENROUTER_MODEL,
                    timeout=10
                )
                raw_response = response.get("content", "").strip()
            
            # Fallback to Mistral
            if not raw_response and settings.MISTRAL_ENABLED and settings.MISTRAL_API_KEY:
                response = call_mistral_chat(
                    prompt_text=prompt,
                    api_key=str(settings.MISTRAL_API_KEY),
                    model=settings.MISTRAL_MODEL,
                    timeout=10
                )
                raw_response = response.get("content", "").strip()

            if raw_response:
                # Clean any common artifacts if the model provides them (e.g. quotes or <rewritten_query> tags)
                clean_response = raw_response.replace("<rewritten_query>", "").replace("</rewritten_query>", "").strip()
                # Remove any leading "Output:" or "Rewritten Query:" if the model hallucinated them
                if clean_response.lower().startswith("output:"):
                    clean_response = clean_response[7:].strip()
                elif clean_response.lower().startswith("rewritten query:"):
                    clean_response = clean_response[16:].strip()
                
                # 🔥 VALIDATION
                words = clean_response.split()
                
                # Rule 1: Length check (Min 2, Max 10)
                if len(words) < 2 or len(words) > 10:
                    clean_response = query
                
                # Rule 2: Blocked words (avoid common transition/explanation terms)
                blocked = ["including", "such as", "and more", "etc"]
                if any(b in clean_response.lower() for b in blocked):
                    clean_response = query
                
                # Rule 3: Expansion limit (prevent excessive hallucination/explanation)
                if len(clean_response) > len(query) * 2:
                    clean_response = query

                logger.info(f"🔄 Query rewritten: '{query}' -> '{clean_response}'")
                return clean_response

        except Exception as e:
            logger.warning(f"LLM query rewritten failed: {e}")
            
        return query

def get_query_rewriter():
    return QueryRewriter()
