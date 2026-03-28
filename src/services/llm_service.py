"""
LLM Service – Mistral API Client
==================================
Thin wrapper around the Mistral REST API.
Reads api_key and model from settings if not passed explicitly.

Import path (used by src/main.py):
    from src.services.llm_service import call_mistral
"""

import logging
from typing import Dict, Any, Optional

import requests

logger = logging.getLogger("fintax")


def call_mistral(
    prompt: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    """
    Send *prompt* to the Mistral chat completions endpoint.

    Args:
        prompt:     Full prompt string (question / RAG prompt).
        api_key:    Mistral API key. Reads ``settings.MISTRAL_API_KEY``
                    automatically if not supplied.
        model:      Mistral model name. Reads ``settings.MISTRAL_MODEL``
                    automatically if not supplied (default: ministral-8b-2512).
        max_tokens: Max tokens in the LLM response.

    Returns:
        Raw JSON response dict from the Mistral API.

    Raises:
        ValueError: if no API key is available.
        requests.HTTPError: on non-2xx HTTP response.
    """
    # ── Resolve api_key / model from settings if not provided ──────────
    if api_key is None or model is None:
        try:
            from src.shared.config import settings as _s
            api_key = api_key or _s.MISTRAL_API_KEY
            model   = model   or _s.MISTRAL_MODEL
        except Exception as exc:
            logger.warning(f"[llm_service] Could not load settings: {exc}")

    if not api_key:
        raise ValueError(
            "Mistral API key not available. "
            "Set MISTRAL_API_KEY in .env or pass api_key explicitly."
        )

    model = model or "ministral-8b-2512"

    # ── Build and send request ──────────────────────────────────────────
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }

    logger.info(f"[llm_service] Calling Mistral model '{model}' (max_tokens={max_tokens})")

    response = requests.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )

    response.raise_for_status()
    return response.json()
