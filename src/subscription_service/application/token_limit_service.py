"""
Token Limit Service
Handles per-request input/output token enforcement.
Ensures answers are always complete (finish=stop).
"""

import logging
from typing import Tuple, Optional

from fastapi import HTTPException

logger = logging.getLogger("fintax")

# Plan-specific length instructions (appended to system prompt)
PLAN_LENGTH_INSTRUCTIONS = {
    "free": (
        "\n\nCRITICAL RESPONSE RULES — YOU MUST FOLLOW:\n"
        "1. Your TOTAL answer MUST be under 1,200 words (approx 1,700 tokens).\n"
        "2. You MUST end with a COMPLETE sentence ending in a period (.).\n"
        "3. NEVER stop mid-sentence or mid-paragraph.\n"
        "4. If the topic is complex:\n"
        "   - Give KEY POINTS only (not full details)\n"
        "   - Use numbered lists to save space\n"
        "   - Skip examples unless essential\n"
        "5. Structure: Brief intro → Key points → Conclusion sentence.\n"
        "6. If you reach 1,000 words, START wrapping up immediately.\n"
        "A short complete answer is ALWAYS better than a long cut answer."
    ),
    "pro": (
        "\n\nCRITICAL RESPONSE RULES — YOU MUST FOLLOW:\n"
        "1. Your TOTAL answer MUST be under 5,500 words (approx 7,700 tokens).\n"
        "2. You MUST end with a COMPLETE sentence ending in a period (.).\n"
        "3. NEVER stop mid-sentence or mid-paragraph.\n"
        "4. If you reach 5,000 words, START wrapping up immediately.\n"
        "5. Provide detailed explanations with examples.\n"
        "A complete detailed answer is always better than a cut answer."
    ),
    "enterprise": (
        "\n\nCRITICAL RESPONSE RULES — YOU MUST FOLLOW:\n"
        "1. Your TOTAL answer MUST be under 11,000 words (approx 15,500 tokens).\n"
        "2. You MUST end with a COMPLETE sentence ending in a period (.).\n"
        "3. NEVER stop mid-sentence or mid-paragraph.\n"
        "4. If you reach 10,000 words, START wrapping up immediately.\n"
        "5. Provide comprehensive expert-level answers.\n"
        "A complete expert answer is always better than a cut answer."
    ),
}

# Upgrade messages shown when plan limit is reached
UPGRADE_MESSAGES = {
    "free": (
        "\n\n> ℹ️ Answer reached Free plan limit (2,048 tokens). "
        "Upgrade to Pro for 4× longer detailed answers."
    ),
    "pro": (
        "\n\n> ℹ️ Answer reached Pro plan limit (8,192 tokens). "
        "Upgrade to Enterprise for 16,000 token expert answers."
    ),
    "enterprise": (
        "\n\n> ℹ️ Answer reached maximum plan limit (16,000 tokens)."
    ),
}


def get_length_instruction(user_plan: str) -> str:
    """
    Get the length instruction to add to system prompt.
    Tells model to self-regulate its answer length.
    """
    p = (user_plan or "free").strip().lower()
    return PLAN_LENGTH_INSTRUCTIONS.get(p, PLAN_LENGTH_INSTRUCTIONS["free"])


def validate_input_tokens(
    actual_input_tokens: int,
    cfg: dict,
    user_plan: str,
) -> None:
    """
    Validate that input prompt does not exceed plan limit.
    Raises HTTP 400 if input is too large.
    """
    max_input = int(cfg.get("max_input_tokens", 32_000))

    if actual_input_tokens > max_input:
        logger.warning(
            "Input too large | plan=%s actual=%d limit=%d",
            user_plan,
            actual_input_tokens,
            max_input,
        )
        raise HTTPException(
            status_code=400,
            detail={
                "error": "input_too_large",
                "plan": user_plan,
                "actual": actual_input_tokens,
                "limit": max_input,
                "message": (
                    f"Your question + context exceeds {max_input} token limit. "
                    "Please shorten your question."
                ),
            },
        )


def calculate_dynamic_max_output(
    cfg: dict,
    actual_input_tokens: int,
    user_plan: str,
) -> Tuple[int, str]:
    """
    Calculate max output tokens dynamically.

    Reserves a completion buffer so the model can finish the last sentence
    before hitting the API max_tokens ceiling (finish=stop vs finish=length).

    Returns: (final_max_output, reason_string)
    """
    plan_max_output = int(cfg.get("max_output_tokens", 2_048))
    max_total = int(cfg.get("max_total_tokens_per_request", 10_048))
    buffer = 150

    output_space = max_total - int(actual_input_tokens)

    if output_space <= 0:
        logger.warning(
            "Input overflow. Giving min 256 tokens. | plan=%s input=%d total_limit=%d",
            user_plan,
            actual_input_tokens,
            max_total,
        )
        return 256, "input_overflow"

    final_output = min(plan_max_output - buffer, output_space)
    final_output = max(final_output, 256)

    reason = "plan_limit_with_buffer"

    logger.info(
        "Token calc | plan=%s plan_max=%d buffer=%d "
        "input=%d space=%d final=%d",
        user_plan,
        plan_max_output,
        buffer,
        actual_input_tokens,
        output_space,
        final_output,
    )

    return final_output, reason


def handle_finish_reason(
    answer: str,
    finish_reason: str,
    max_tokens: int,
    plan_max: int,
    user_plan: str,
    completion_tokens: Optional[int] = None,
) -> Tuple[str, bool]:
    """
    Handle finish_reason from Mistral API.

    Returns: (answer_text, was_truncated)
    """
    if finish_reason == "stop":
        used = completion_tokens if completion_tokens is not None else 0
        logger.info(
            "Answer complete | finish=stop | tokens=%d/%d",
            used,
            max_tokens,
        )
        return answer, False

    # finish=length: only treat as unexpected bug when we allocated the full plan cap
    # but the API returned length with completion well below that cap (misconfiguration).
    if completion_tokens is not None and max_tokens >= plan_max:
        if completion_tokens < max(plan_max // 2, 1):
            logger.error(
                "BUG: finish=length but completion=%d with plan_max=%d allocated=%d",
                completion_tokens,
                plan_max,
                max_tokens,
            )

    logger.info(
        "Answer reached plan limit | finish=length | plan=%s max_tokens=%d",
        user_plan,
        max_tokens,
    )

    note = UPGRADE_MESSAGES.get((user_plan or "free").strip().lower(), "")
    return answer + note, True
