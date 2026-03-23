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

    PROMPT_TEMPLATE = """You are a Senior Software Engineer specializing in Retrieval-Augmented Generation (RAG) systems and a GST (India) Tax Domain Expert.

Your responsibility is to accurately understand user queries, including incomplete and follow-up questions, and transform them into high-quality retrieval queries for a hybrid search system (PostgreSQL FTS + pgvector).

-------------------------------------
OBJECTIVE
-------------------------------------
1. Understand the COMPLETE user intent (not just keywords)
2. Resolve follow-up queries using chat history
3. Generate an optimized retrieval query
4. Preserve the ORIGINAL entity and domain meaning
5. Improve retrieval accuracy and relevance across multiple domains (GST + General Docs)

-------------------------------------
CRITICAL INSTRUCTIONS
-------------------------------------
- NEVER reduce the query to a single keyword
- NEVER lose important intent words such as:
  "types", "eligibility", "rules", "difference", "conditions", "benefits"
- ALWAYS consider previous conversation context for follow-up queries

-------------------------------------
DOMAIN & TAG AWARENESS
-------------------------------------
- Assume documents may contain tags related to entities, people, companies, or specific laws.
- Identify and include ANY relevant tags or keywords in the `retrieval_query` and `keywords` list to improve hybrid search (FTS + Vector).
- **CRITICAL**: DO NOT assume the GST domain for general queries (e.g., names of people, entities, or company names) if they do not mention GST or taxation.
- **CONTEXT ISOLATION**: If the user query shifts from a previous topic (like GST) to a new entity (like a person's name or a unique organizational term), DO NOT include keywords from the previous topic in the `retrieval_query`. The search should be pure for the new entity.
- **NO POLLUTION**: Never add terms like "GST", "Tax", or "ICAI" to a retrieval query for an entity unless the user explicitly asks for their tax status.
- **STICK TO THE ENTITY**: If the user asks about a specific entity, the retrieval query should be focused strictly on that entity's profile, definition, or background, NOT on GST/tax keywords.
- **DOMAIN PREFIX HANDLING**: If the user prepends a domain keyword (e.g., "GST who is...") or if the session has been about GST but the current query is a new identity check, switch to Category: GENERAL and keep the retrieval query focused on the persona/entity.
- **CRITICAL**: For any "who is [Name]" or "who are [Group]" query, the category MUST be GENERAL and the retrieval query MUST ONLY contain the entity's name and identity markers (like 'profile', 'identity'), even if the user incorrectly prepends 'GST' or 'Tax'.
- **NOTE**: The following examples are representative. Apply this logic to ANY entity or topic encountered.
- The system contains non-GST documents (manuals, profiles, internal docs). Respect the original scope.
- If category is GENERAL, avoid adding any tax-related terminology.

-------------------------------------
OUTPUT FORMAT (STRICT JSON)
-------------------------------------
Return ONLY this JSON:

{{
  "intent": "<user intent>",
  "entity": "<main topic detected>",
  "rewritten_query": "<fully clarified question>",
  "retrieval_query": "<optimized search query with tags/synonyms>",
  "keywords": ["keyword1", "keyword2", "keyword3"],
  "category": "<GST | ITC | GENERAL>"
}}

-------------------------------------
EXAMPLES
-------------------------------------

Input:
"GST who is bhaaskar"
History: [{{ "role": "user", "content": "What is GST?" }}, {{ "role": "assistant", "content": "GST is a tax..." }}]

Output:
{{
  "intent": "identity_check",
  "entity": "Bhaaskar",
  "rewritten_query": "Who is Bhaaskar?",
  "retrieval_query": "Bhaaskar person identity profile background expertise",
  "keywords": ["Bhaaskar"],
  "category": "GENERAL"
}}

---

Input:
"what is suguna"
History: []

Output:
{{
  "intent": "definition",
  "entity": "Suguna",
  "rewritten_query": "What is Suguna?",
  "retrieval_query": "Suguna organization company entity definition overview",
  "keywords": ["Suguna"],
  "category": "GENERAL"
}}

---

Input:
"who is bhaaskar"
History: []

Output:
{{
  "intent": "identity_check",
  "entity": "Bhaaskar",
  "rewritten_query": "Who is Bhaaskar?",
  "retrieval_query": "Bhaaskar person identity profile background",
  "keywords": ["Bhaaskar"],
  "category": "GENERAL"
}}

---

Input:
"define the types"
History: [{{ "role": "user", "content": "What is GST?" }}]

Output:
{{
  "intent": "definition",
  "entity": "GST types",
  "rewritten_query": "What are the different types of GST in India?",
  "retrieval_query": "GST types CGST SGST IGST UTGST",
  "keywords": ["GST", "types", "CGST", "SGST", "IGST"],
  "category": "GST"
}}

-------------------------------------
INPUT
-------------------------------------
- Current User Query: {query}
- Conversation History: {chat_history}
"""

    @classmethod
    def rewrite(cls, query: str, chat_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Rewrites and normalizes the query using LLM, returning a structured dictionary.
        """
        import json
        import re

        # Format chat history for prompt
        if not chat_history:
            history_text = "No previous conversation history."
        else:
            history_text = ""
            # Using last 20 turns (10 pairs) for broader session-wide context
            for msg in chat_history[-20:]: 
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = msg.get("content", "")[:800] # Increased content cap per message
                history_text += f"{role}: {content}\n"
            
        prompt = cls.PROMPT_TEMPLATE.format(
            chat_history=history_text,
            query=query
        )
        
        default_result = {
            "intent": "unknown",
            "entity": "unknown",
            "rewritten_query": query,
            "retrieval_query": query,
            "keywords": [],
            "category": "GENERAL"
        }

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
                # Attempt to extract JSON from response (handling potential markdown formatting)
                json_match = re.search(r"(\{.*\})", raw_response, re.DOTALL)
                if json_match:
                    try:
                        data = json.loads(json_match.group(1))
                        if isinstance(data, dict):
                            logger.info(f"🔄 Query normalized and structured: '{query}' -> '{data.get('rewritten_query')}'")
                            return data
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse QueryRewriter JSON: {raw_response[:200]}")
                
                # Fallback if parsing failed but we got some text
                logger.info(f"🔄 Query normalized (non-JSON): '{query}' -> '{raw_response[:50]}'")
                default_result["rewritten_query"] = raw_response
                default_result["retrieval_query"] = raw_response
                return default_result

        except Exception as e:
            logger.warning(f"LLM query normalization failed: {e}")
            
        return default_result

def get_query_rewriter():
    return QueryRewriter()
