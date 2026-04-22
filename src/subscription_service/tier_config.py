"""Central subscription tier limits (single source of truth for TIER_CONFIG)."""

from __future__ import annotations

from typing import Any, Dict, Final, Literal

PlanName = Literal["free", "pro", "enterprise"]

TIER_CONFIG: Final[Dict[PlanName, Dict[str, Any]]] = {
    "free": {
        "tokens_per_month": 3_000_000,
        "requests_per_minute": 10,
        "tokens_per_minute": 50_000,
        "max_input_tokens": 8_000,
        "max_output_tokens": 2_048,
        "max_total_tokens_per_request": 10_048,
        "max_chunks": 5,
        "max_context_chars": 18_000,
        "history_days": 30,
        "can_continue_chat": False,
        "edit_costs_request": True,
        "edit_version_history": False,
        "categories_allowed": ["GST", "INCOME_TAX", "GENERAL"],
        "languages": ["en"],
        "max_sessions": 600,
    },
    "pro": {
        "tokens_per_month": 15_000_000,
        "requests_per_minute": 30,
        "tokens_per_minute": 150_000,
        "max_input_tokens": 16_000,
        "max_output_tokens": 8_192,
        "max_total_tokens_per_request": 24_192,
        "max_chunks": 5,
        "max_context_chars": 36_000,
        "history_days": 365,
        "can_continue_chat": True,
        "edit_costs_request": True,
        "edit_version_history": True,
        "categories_allowed": ["GST", "INCOME_TAX", "TDS", "ROC", "GENERAL"],
        "languages": ["en", "ta", "hi"],
        "max_sessions": 73_000,
    },
    "enterprise": {
        "tokens_per_month": 50_000_000,
        "requests_per_minute": 50,
        "tokens_per_minute": 500_000,
        "max_input_tokens": 32_000,
        "max_output_tokens": 16_000,
        "max_total_tokens_per_request": 48_000,
        "max_chunks": 5,
        "max_context_chars": 60_000,
        "history_days": -1,
        "can_continue_chat": True,
        "edit_costs_request": False,
        "edit_version_history": True,
        "categories_allowed": "all",
        "languages": "all",
        "max_sessions": -1,
    },
}
