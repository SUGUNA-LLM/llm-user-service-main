"""
Dummy/experimental tokenizer module using `mistral-common`.

This DOES NOT replace the existing `src.utils.extended_tokenizer.ExtendedTokenizer`.
It exists so you can quickly validate "official" Mistral tokenization in this repo
without changing production behavior.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger("fintax")


class ExtendedTokenizer:
    def __init__(self) -> None:
        """
        Initialize the Mistral tokenizer using `mistral-common` (if installed).
        """
        try:
            from mistral_common.tokens.tokenizers.mistral import MistralTokenizer  # type: ignore

            logger.info("[Tokenizer] Loading (official): mistral-common")
            self.tokenizer = MistralTokenizer.from_pretrained()
            self.model_name = "mistral-common"
            self.backend = "mistral_common"
        except Exception as exc:  # includes ImportError
            logger.error("[Tokenizer] INIT ERROR: %s", exc, exc_info=True)
            raise RuntimeError(
                "Failed to load Mistral tokenizer via `mistral-common`. "
                "Install `mistral-common` (and its dependencies) to use this dummy module."
            ) from exc

    def get_token_details(self, text: str) -> Dict[str, Any]:
        """
        Tokenize text using the official Mistral tokenizer.
        Returns tokens, token count, and logs details.
        """
        if not text or not isinstance(text, str):
            logger.error("[Tokenizer] Invalid input: %s", text)
            return {"text": str(text), "tokens": [], "count": 0}

        try:
            tokenization_start = datetime.now(timezone.utc).isoformat(timespec="seconds")

            token_ids = self.tokenizer.encode(text)

            tokens: Optional[list[str]] = None
            # Convert IDs to token strings if supported (debug only).
            try:
                tokens = [self.tokenizer.id_to_token(i) for i in token_ids]
            except Exception:
                tokens = None

            result = {
                "text": text,
                "tokens": tokens or [],
                "count": len(token_ids),
            }

            logger.info("[TOKENS] count=%d", result["count"])
            print("\n==============================", flush=True)
            print(f"Tokenizer Start (UTC): {tokenization_start}", flush=True)
            print(f"Tokenizer Model: {self.model_name} ({self.backend})", flush=True)
            print(f"Question: {text}", flush=True)
            print(f"Token Count: {result['count']}", flush=True)
            if tokens is not None:
                print(f"Tokens: {result['tokens']}", flush=True)
            print("==============================\n", flush=True)

            return result
        except Exception as exc:
            logger.error("[Tokenizer] ERROR: %s", exc, exc_info=True)
            print(f"❌ TOKENIZER ERROR: {exc}", flush=True)
            return {"text": text, "tokens": [], "count": 0}


_instance: Optional[ExtendedTokenizer] = None


def get_extended_tokenizer() -> ExtendedTokenizer:
    global _instance
    if _instance is None:
        _instance = ExtendedTokenizer()
    return _instance


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    tokenizer = get_extended_tokenizer()
    out = tokenizer.get_token_details("How to file GST returns?")
    print("Final Result:", out)

