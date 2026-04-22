import logging
import re
from typing import Any, Dict, List, Optional

from src.utils.extended_tokenizer import get_extended_tokenizer

logger = logging.getLogger("fintax")


def _user_input_strict_ascii() -> bool:
    """Enterprise: English-only pipelines can enable strict ASCII stripping via settings."""
    try:
        from src.shared.config import settings

        return bool(getattr(settings, "USER_INPUT_STRICT_ASCII", False))
    except Exception:
        return False

# Enterprise guard: max tokenizer positions for a single user query string (before RAG/LLM).
DEFAULT_USER_QUERY_MAX_TOKENS = 2048

# PDF / mojibake noise: e.g. "<0xAF>" placeholders, U+FFFD, invalid UTF-8 sequences.
_RE_HEX_BYTE_PLACEHOLDER = re.compile(r"<0x[0-9A-Fa-f]+>", re.IGNORECASE)


def remove_invalid_chars(text: str) -> str:
    """Drop bytes that are not valid UTF-8 when round-tripped (common production fix)."""
    if not text or not isinstance(text, str):
        return ""
    return text.encode("utf-8", "ignore").decode("utf-8")


def remove_hex_placeholders(text: str) -> str:
    """Remove literal patterns like <0xAF> that leak from broken PDF/hex dumps."""
    if not text:
        return ""
    return _RE_HEX_BYTE_PLACEHOLDER.sub("", text)


def remove_disallowed_control_chars(text: str) -> str:
    """
    Remove C0/C1 control characters except TAB/LF/CR.
    Keeps Tamil, Devanagari, and all other printable Unicode (unlike ASCII-only stripping).
    """
    if not text:
        return ""
    out: List[str] = []
    for ch in text:
        o = ord(ch)
        if o in (9, 10, 13):
            out.append(ch)
            continue
        if o < 32 or o == 127:
            continue
        if 128 <= o <= 159:
            continue
        out.append(ch)
    return "".join(out)


def clean_text_ascii_strict(text: str) -> str:
    """
    Strict English-only clean: hex placeholders, U+FFFD, non-printable (outside ASCII 0x20-0x7E) → space.
    Strips Tamil and all non-ASCII. Use only when ``USER_INPUT_STRICT_ASCII`` is enabled.
    """
    if not text or not isinstance(text, str):
        return ""
    text = re.sub(r"<0x[0-9A-Fa-f]+>", "", text, flags=re.IGNORECASE)
    text = text.replace("\ufffd", "")
    text = re.sub(r"[^\x20-\x7E]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_encoding_noise(text: str) -> str:
    """
    Production pre-pass: hex placeholders, replacement char, UTF-8 sanitize, control chars.
    Then normalize runs of whitespace (safe for chat queries and chunk snippets).
    """
    if not text or not isinstance(text, str):
        return ""
    text = remove_hex_placeholders(text)
    text = text.replace("\ufffd", "")
    text = remove_invalid_chars(text)
    text = remove_disallowed_control_chars(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_text(text: str) -> str:
    """Strip encoding noise, then markdown-heavy patterns and noisy symbols; normalize whitespace."""
    if not text or not isinstance(text, str):
        return ""
    if _user_input_strict_ascii():
        text = clean_text_ascii_strict(text)
    else:
        text = clean_encoding_noise(text)
    if not text:
        return ""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`(.*?)`", r"\1", text)
    text = re.sub(r"#+\s", "", text)
    text = re.sub(r"[<>{}[\]]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_input(text: str, max_tokens: int = DEFAULT_USER_QUERY_MAX_TOKENS) -> str:
    """
    Token-truncate user-facing text using the same HuggingFace tokenizer as ExtendedTokenizer.
    Falls back to character truncation if the tokenizer is unavailable.
    """
    if not text or not isinstance(text, str):
        return ""
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    try:
        ext = get_extended_tokenizer()
        tok = getattr(ext, "tokenizer", None)
        if tok is None:
            # Offline tokenizer path: use the same fallback tokenization as ExtendedTokenizer.
            try:
                tokens = getattr(ext, "_simple_tokenize")(cleaned)  # type: ignore[misc]
                if len(tokens) <= max_tokens:
                    return cleaned
                return " ".join(tokens[:max_tokens]).strip()
            except Exception:
                return cleaned[: max_tokens * 4]

        ids = tok.encode(cleaned, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return cleaned

        ids = ids[:max_tokens]
        return tok.decode(ids, skip_special_tokens=True).strip()
    except Exception as e:
        logger.warning("[tokenizer_service] safe_input fallback: %s", e, exc_info=True)
        return cleaned[: max_tokens * 4]


def clean_output(text: str) -> str:
    """Remove encoding noise, then strip common markdown-like symbols from model output."""
    if not text or not isinstance(text, str):
        return ""
    text = clean_encoding_noise(text)
    if not text:
        return ""
    text = re.sub(r"[*#`]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def sanitize_user_query(
    text: str,
    max_tokens: int = DEFAULT_USER_QUERY_MAX_TOKENS,
) -> str:
    """
    Combined safe path for inbound chat questions: clean + token cap.
    If cleaning removes everything, returns the original stripped (bounded) so the pipeline still runs.
    """
    if not text or not isinstance(text, str):
        return ""
    original = text.strip()
    out = safe_input(original, max_tokens=max_tokens)
    if out.strip():
        return out
    return original[: max_tokens * 4] if original else ""


def count_prompt_tokens(
    *,
    prompt_text: Optional[str] = None,
    system_prompt: str = "",
    chunks: Optional[List[str]] = None,
    question: str = "",
) -> Dict[str, Any]:
    """Return token counts for RAG/chat prompts.

    Prefer ``prompt_text`` when the full rendered prompt is available (most accurate).
    Otherwise sums system prompt, chunk texts, and question (approximate vs joint tokenization).
    """
    if prompt_text is not None:
        detail = get_token_details(prompt_text)
        total = int(detail.get("count") or 0)
        return {
            "system_tokens": total,
            "chunks_tokens": 0,
            "question_tokens": 0,
            "total_input": total,
            "fits_context": total < 30_000,
        }

    sys_t = int(get_token_details(system_prompt).get("count") or 0) if system_prompt else 0
    chk_t = 0
    for t in chunks or []:
        chk_t += int(get_token_details(t or "").get("count") or 0)
    q_t = int(get_token_details(question or "").get("count") or 0) if question else 0
    total = sys_t + chk_t + q_t
    return {
        "system_tokens": sys_t,
        "chunks_tokens": chk_t,
        "question_tokens": q_t,
        "total_input": total,
        "fits_context": total < 30_000,
    }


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