import logging
from typing import Dict, Any
from src.utils.extended_tokenizer import get_extended_tokenizer

logger = logging.getLogger("fintax")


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