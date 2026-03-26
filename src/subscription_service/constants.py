"""Subscription tier configuration and pricing constants."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Final, Literal, TypedDict


PlanName = Literal["free", "pro", "enterprise"]


class TierConfig(TypedDict, total=False):
    """Configuration values enforced per subscription tier."""

    requests_per_day: int
    tokens_per_month: int
    max_sessions: int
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
        "max_sessions": 600,
        "max_chunks": 3,
        "max_output_tokens": 2_048,
        "max_context_chars": 18_000,
        "history_days": 30,
        "can_continue_chat": True,
        "edit_costs_request": True,
        "edit_version_history": False,
        "categories_allowed": ["GST", "INCOME_TAX", "GENERAL"],
        "languages": ["en"],
    },
    "pro": {
        "requests_per_day": 200,
        "tokens_per_month": 15_000_000,
        "max_sessions": 73_000,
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
        "max_sessions": -1,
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

# NOTE: Paid plans use calendar-month boundaries for token budget (see next_calendar_month_start_utc).
# DEFAULT_PLAN_DURATION_DAYS is reserved for optional fixed-length subscriptions (e.g. annual); when
# set to None, expiry is derived from the calendar month, not rolling N days.
DEFAULT_PLAN_DURATION_DAYS: Final[dict[PlanName, int | None]] = {
    "free": None,
    "pro": None,
    "enterprise": None,
}


def next_calendar_month_start_utc(reference: datetime) -> datetime:
    """First instant of the calendar month *after* the month containing `reference` (UTC naive).

    Used for ``expires_at`` / ``plan_expires_at`` so monthly token budget aligns with calendar
    months (reset on the 1st), not 30 days from signup or a rolling window.

    Examples:
        March 15, 2026 10:00 -> April 1, 2026 00:00:00
        March 31, 2026 23:59 -> April 1, 2026 00:00:00
    """
    y, m = reference.year, reference.month
    if m == 12:
        return datetime(y + 1, 1, 1, 0, 0, 0)
    return datetime(y, m + 1, 1, 0, 0, 0)

