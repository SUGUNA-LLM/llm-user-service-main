import logging
from typing import List, Dict, Any

logger = logging.getLogger("fintax")

GST_DOMAIN_TOKENS: List[str] = [
    "GST", "GSTIN", "ITC", "CGST", "SGST", "IGST",
    "TDS", "TCS", "Section_80C", "Section_194C",
    "GST_return", "GST_registration", "Section_16",
    "Section_22", "ITR", "HRA", "Form_16",
    "Sathyamoorthy",
]


class ExtendedTokenizer:

    def __init__(self) -> None:
        self.tokenizer = None

        try:
            from transformers import AutoTokenizer
            from src.shared.config import settings

            model_name = settings.TOKENIZER_MODEL
            logger.info(f"[Tokenizer] Loading: {model_name}")

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)

            added = self.tokenizer.add_tokens(GST_DOMAIN_TOKENS)
            logger.info(f"[Tokenizer] Added {added} custom tokens")

        except Exception as exc:
            logger.error(f"[Tokenizer] INIT FAILED: {exc}", exc_info=True)
            self.tokenizer = None  # 🔴 DO NOT crash app

    # ------------------------------------------------------------------

    def get_token_details(self, text: str) -> Dict[str, Any]:

        # ✅ Input validation
        if not text or not isinstance(text, str):
            logger.error(f"[Tokenizer] Invalid input: {text}")
            return {"text": str(text), "tokens": [], "count": 0}

        # ❌ Tokenizer not loaded
        if self.tokenizer is None:
            logger.error("[Tokenizer] Tokenizer not initialized")
            return {"text": text, "tokens": [], "count": 0}

        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            tokens = self.tokenizer.convert_ids_to_tokens(ids)

            clean_tokens = [
                t for t in tokens if t and t.strip() and t != "▁"
            ]

            result = {
                "text": text,
                "tokens": clean_tokens,
                "count": len(clean_tokens),
            }

            # 🔥 EXACT TERMINAL OUTPUT (your required format)
            print("\n==============================", flush=True)
            print(f"Question: {text}", flush=True)
            print(f"Token Count: {result['count']}", flush=True)
            print(f"Tokens: {result['tokens']}", flush=True)
            print("==============================\n", flush=True)

            # also log (production)
            logger.info(f"[TOKENS] count={result['count']}")

            return result

        except Exception as exc:
            logger.error(f"[Tokenizer] ERROR: {exc}", exc_info=True)
            print(f"❌ TOKENIZER ERROR: {exc}", flush=True)

            return {"text": text, "tokens": [], "count": 0}


# ------------------------------------------------------------------

_instance = None


def get_extended_tokenizer() -> ExtendedTokenizer:
    global _instance
    if _instance is None:
        _instance = ExtendedTokenizer()
    return _instance