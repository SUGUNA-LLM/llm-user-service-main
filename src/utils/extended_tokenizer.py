"""
ExtendedTokenizer – GST / TAX Domain
=====================================
Wraps mistralai/Mistral-7B-Instruct-v0.1 and injects custom domain tokens
so that GST terms (GSTIN, Section_80C …) are never split into sub-word pieces.

Import chain:
  src.utils.tokenizer_service → src.utils.extended_tokenizer
"""

import logging
from typing import List, Dict, Any

logger = logging.getLogger("fintax")

# ---------------------------------------------------------------------------
# Domain tokens – added as atomic vocabulary units
# ---------------------------------------------------------------------------
GST_DOMAIN_TOKENS: List[str] = [
    "GST",
    "GSTIN",
    "ITC",
    "CGST",
    "SGST",
    "IGST",
    "TDS",
    "TCS",
    "Section_80C",
    "Section_194C",
    # backward-compat tokens kept from earlier sessions
    "GST_return",
    "GST_registration",
    "Section_16",
    "Section_22",
    "ITR",
    "HRA",
    "Form_16",
    # other word
    "Sathyamoorthy",
]


class ExtendedTokenizer:
    """
    Singleton-friendly tokenizer wrapper with GST domain vocabulary.

    Usage:
        from src.utils.extended_tokenizer import ExtendedTokenizer
        tok = ExtendedTokenizer()
        tok.get_token_details("GSTIN of Section_80C filer")
    """

    def __init__(self) -> None:
        # Deferred import: avoids crash at module load if transformers not yet
        # fully installed; raises clearly on first actual use instead.
        try:
            from transformers import AutoTokenizer
            from src.shared.config import settings

            model_name = settings.TOKENIZER_MODEL
            logger.info(f"[ExtendedTokenizer] Loading tokenizer from '{model_name}' …")

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.custom_tokens = list(GST_DOMAIN_TOKENS)

            added = self.tokenizer.add_tokens(self.custom_tokens)
            logger.info(
                f"[ExtendedTokenizer] ✅ Added {added} custom GST/TAX tokens "
                f"to vocabulary (total custom: {len(self.custom_tokens)})"
            )

        except Exception as exc:
            logger.error(f"[ExtendedTokenizer] ❌ Tokenizer load failed: {exc}")
            raise

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_token_details(self, text: str) -> Dict[str, Any]:
        """
        Tokenise *text* without special BOS/EOS tokens.

        Space-only and SentencePiece sentinel tokens (``▁``) are removed
        so only meaningful content tokens are returned.

        Returns:
            {
                "text":   original string,
                "tokens": list of clean token strings,
                "count":  number of clean tokens (int)
            }
        """
        if not text:
            return {"text": text, "tokens": [], "count": 0}

        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            tokens = self.tokenizer.convert_ids_to_tokens(ids)

        # ✅ Remove SentencePiece space sentinel and whitespace-only tokens
            clean_tokens = [
                t for t in tokens
                if t and t.strip() and t != "▁"
            ]

            result = {
                "text": text,
                "tokens": clean_tokens,
                "count": len(clean_tokens),
            }

            # 🔥 FORCE VIVID TERMINAL PRINT TO USER PROMPT (Bypasses Uvicorn Buffers)
            print("\n" + "🔥" * 30, flush=True)
            print("🟢 EXTENDED TOKENIZER ANALYSIS", flush=True)
            print("🔥" * 30, flush=True)
            print(f"❓ Question   : {text[:200]}", flush=True)
            print(f"🔢 Token Count: {result['count']}", flush=True)
            print(f"🔡 Tokens     : {result['tokens']}", flush=True)
            print("🔥" * 30 + "\n", flush=True)

            return result

        except Exception as exc:
            logger.error(f"[ExtendedTokenizer] get_token_details error: {exc}")
            print(f"\n🔴 TOKENIZER ERROR: {exc}\n", flush=True)
            return {"text": text, "tokens": [], "count": 0}

    # Optional helper proxies for callers that need raw encode/decode
    def encode(self, text: str, **kwargs) -> List[int]:
        return self.tokenizer.encode(text, **kwargs)

    def decode(self, token_ids: List[int], **kwargs) -> str:
        return self.tokenizer.decode(token_ids, **kwargs)

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size


# ---------------------------------------------------------------------------
# Module-level singleton – created lazily on first import
# ---------------------------------------------------------------------------

_instance: "ExtendedTokenizer | None" = None


def get_extended_tokenizer() -> ExtendedTokenizer:
    """Return the module-level singleton (thread-safe for read-only use)."""
    global _instance
    if _instance is None:
        _instance = ExtendedTokenizer()
    return _instance
