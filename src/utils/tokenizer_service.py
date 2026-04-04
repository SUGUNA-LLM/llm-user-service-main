import logging
from typing import Any, Dict, List, Optional

from src.utils.extended_tokenizer import get_extended_tokenizer

logger = logging.getLogger("fintax")


def count_prompt_tokens(
    *,
    prompt_text: Optional[str] = None,
    system_prompt: str = "",
    chunks: Optional[List[str]] = None,
    question: str = "",
) -> Dict[str, int]:
    """Return token counts for RAG/chat prompts.

    Prefer ``prompt_text`` when the full rendered prompt is available (most accurate).
    Otherwise concatenates optional parts for a best-effort count.
    """
    if prompt_text is not None:
        detail = get_token_details(prompt_text)
        total = int(detail.get("count") or 0)
        return {"total_input": total}

    parts: list[str] = []
    if system_prompt:
        parts.append(system_prompt)
    for t in chunks or []:
        parts.append(t or "")
    if question:
        parts.append(question)
    combined = "\n\n".join(parts)
    detail = get_token_details(combined)
    total = int(detail.get("count") or 0)
    return {"total_input": total}


def get_token_details(text: str) -> Dict[str, Any]:

    if not text or not isinstance(text, str):
        logger.error(f"[tokenizer_service] Invalid input: {text}")
        return {"text": str(text), "tokens": [], "count": 0}

    try:
        tokenizer = get_extended_tokenizer()

        if tokenizer is None:
            raise ValueError("Tokenizer not available")

        result = tokenizer.get_token_details(text)

        logger.info(f"[tokenizer_service] Token Count: {result.get('count')}")

        return result

    except Exception as e:
        logger.error(f"[tokenizer_service] ERROR: {e}", exc_info=True)
        return {"text": text, "tokens": [], "count": 0}