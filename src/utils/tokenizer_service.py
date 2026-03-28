"""
Tokenizer Service
=================
Thin façade over ExtendedTokenizer for use throughout the application.

Import path (used by src/main.py):
    from src.utils.tokenizer_service import get_token_details
"""

import logging
from src.utils.extended_tokenizer import ExtendedTokenizer

logger = logging.getLogger("fintax")

# ---------------------------------------------------------------------------
# Module-level singleton — loaded once on first import of this module
# ---------------------------------------------------------------------------
try:
    ext_tokenizer = ExtendedTokenizer()
    logger.info("[tokenizer_service] ✅ ExtendedTokenizer ready")
except Exception as exc:
    logger.error(f"[tokenizer_service] ❌ Failed to initialise ExtendedTokenizer: {exc}")
    raise


# ---------------------------------------------------------------------------
# Public API (backward-compatible)
# ---------------------------------------------------------------------------

def get_token_details(text: str) -> dict:
    """
    Tokenise *text* with the GST/TAX extended tokenizer.

    Returns:
        {
            "text":   str,
            "tokens": list[str],
            "count":  int
        }
    """
    return ext_tokenizer.get_token_details(text)
