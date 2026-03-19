"""Subscription tier configuration and pricing constants."""

from __future__ import annotations

from typing import Any, Dict, Final, Literal, TypedDict


PlanName = Literal["free", "pro", "enterprise"]


class TierConfig(TypedDict, total=False):
    """Configuration values enforced per subscription tier."""

    requests_per_day: int
    tokens_per_month: int
    max_chunks: int
    max_output_tokens: int
    max_context_chars: int
    history_days: int
    can_continue_chat: bool
    edit_costs_request: bool
    edit_version_history: bool
    categories_allowed: Any
    languages: Any


TIER_CONFIG: Final[Dict[PlanName, TierConfig]] = {
    "free": {
        "requests_per_day": 20,
        "tokens_per_month": 3_000_000,
        "max_chunks": 3,
        "max_output_tokens": 2_048,
        "max_context_chars": 18_000,
        "history_days": 30,
        "can_continue_chat": False,
        "edit_costs_request": True,
        "edit_version_history": False,
        "categories_allowed": ["GST", "INCOME_TAX", "GENERAL"],
        "languages": ["en"],
    },
    "pro": {
        "requests_per_day": 200,
        "tokens_per_month": 15_000_000,
        "max_chunks": 6,
        "max_output_tokens": 8_192,
        "max_context_chars": 36_000,
        "history_days": 365,
        "can_continue_chat": True,
        "edit_costs_request": True,
        "edit_version_history": True,
        "categories_allowed": ["GST", "INCOME_TAX", "TDS", "ROC", "GENERAL"],
        "languages": ["en", "ta", "hi"],
    },
    "enterprise": {
        "requests_per_day": -1,
        "tokens_per_month": 50_000_000,
        "max_chunks": 8,
        "max_output_tokens": 16_000,
        "max_context_chars": 60_000,
        "history_days": -1,
        "can_continue_chat": True,
        "edit_costs_request": False,
        "edit_version_history": True,
        "categories_allowed": "all",
        "languages": "all",
    },
}


# -----------------------------------------------------------------------------
# Pricing / plan behavior (paise)
# -----------------------------------------------------------------------------

# NOTE: amounts are in paise. Adjust as needed.
PLAN_PRICING_PAISE: Final[dict[PlanName, int]] = {
    "free": 0,
    "pro": 49900,  # Rs 499
    "enterprise": 199900,  # Rs 1999 (adjust as needed)
}

PLAN_CURRENCY: Final[str] = "INR"

# NOTE: subscription durations are not specified in your requirements.
# We keep them as "no explicit expiry" by default for mock gateway.
DEFAULT_PLAN_DURATION_DAYS: Final[dict[PlanName, int | None]] = {
    "free": None,
    "pro": None,
    "enterprise": None,
}

