# src/rag_service/domain/keyword_extractor.py
import logging
from typing import Optional

from src.rag_service.infrastructure.mistral import call_openrouter_chat, call_mistral_chat
from src.shared.config import settings

logger = logging.getLogger("fintax")

class KeywordExtractor:
    """
    Extracts the most important keyword or entity from a query using an LLM.
    """

    PROMPT_TEMPLATE = """Extract the most important keyword or entity from the query.

RULES:
- Ignore stopwords (the, is, what, etc.)
- Prefer domain terms (GST, ITC, tax, etc.)
- Return ONLY ONE keyword

Examples:

Input: what is gst  
Output: GST  

Input: explain input tax credit  
Output: input tax credit  

Input: tell me about gst returns  
Output: GST returns

INPUT:
{query}"""

    @classmethod
    async def extract(cls, query: str) -> str:
        """
        Extracts the keyword using the LLM. 
        Falls back to a simple rule-based approach if the LLM call fails.
        """
        if not query:
            return ""
            
        prompt = cls.PROMPT_TEMPLATE.format(query=query)
        
        try:
            # Try OpenRouter first (default)
            if settings.OPENROUTER_API_KEY:
                response = call_openrouter_chat(
                    prompt_text=prompt,
                    api_key=str(settings.OPENROUTER_API_KEY),
                    model=settings.OPENROUTER_MODEL,
                    timeout=5 # Short timeout for extraction
                )
                keyword = response.get("content", "").strip()
                if keyword:
                    return keyword
            
            # Fallback to Mistral
            if settings.MISTRAL_ENABLED and settings.MISTRAL_API_KEY:
                response = call_mistral_chat(
                    prompt_text=prompt,
                    api_key=str(settings.MISTRAL_API_KEY),
                    model=settings.MISTRAL_MODEL,
                    timeout=5
                )
                keyword = response.get("content", "").strip()
                if keyword:
                    return keyword
                    
        except Exception as e:
            logger.warning(f"LLM keyword extraction failed: {e}")
            
        # Final fallback: legacy rule-based extraction
        keyword = cls._fallback_extract(query)
        
        # QUALITY CHECK: If the query is already very short (e.g. "what is gst"), 
        # the keyword might be identical or redundant. If keyword is too short, use full query.
        if len(query.split()) <= 3:
            return query.strip()
            
        return keyword

    @classmethod
    def _fallback_extract(cls, query: str) -> str:
        """Legacy rule-based keyword extraction logic."""
        import re
        stopwords = ["who", "is", "what", "tell", "about", "mr", "mrs", "ms", "dr", "how", "to", "explain", "the", "a", "an"]
        cleaned = re.sub(r"[.,#!$%\^&\*;:{}=\-_`~()]", " ", query.lower())
        words = cleaned.split()
        filtered = [w for w in words if w not in stopwords]
        return filtered[0] if filtered else query.lower().strip()
