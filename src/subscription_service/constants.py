"""Subscription tier configuration and pricing constants."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Final, Literal, TypedDict

from src.subscription_service.tier_config import TIER_CONFIG as _TIER_CONFIG

PlanName = Literal["free", "pro", "enterprise"]


class TierConfig(TypedDict, total=False):
    """Configuration values enforced per subscription tier."""

    tokens_per_month: int
    requests_per_minute: int
    tokens_per_minute: int
    max_input_tokens: int
    max_output_tokens: int
    max_total_tokens_per_request: int
    max_sessions: int
    max_chunks: int
    max_context_chars: int
    history_days: int
    can_continue_chat: bool
    edit_costs_request: bool
    edit_version_history: bool
    categories_allowed: Any
    languages: Any


TIER_CONFIG: Final[Dict[PlanName, TierConfig]] = _TIER_CONFIG  # type: ignore[assignment]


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
        March 1, 2026 00:00:00 -> April 1, 2026 00:00:00
    """
    if reference.month == 12:
        return datetime(reference.year + 1, 1, 1, 0, 0, 0)
    return datetime(reference.year, reference.month + 1, 1, 0, 0, 0)
