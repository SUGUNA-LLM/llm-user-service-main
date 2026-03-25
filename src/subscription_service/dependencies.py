"""FastAPI dependencies for subscription enforcement.

These dependencies are designed to be used by async endpoints (AsyncSession).
They do NOT modify your JWT/auth implementation; they only read the current user
email via `src.shared.security.get_current_user_email`.

Key design decisions
--------------------
* detect_all_categories() scans the FULL question and returns EVERY category
  found (e.g. ["GST", "TDS"] for "what is GST and TDS?").
* check_category() blocks if ANY detected category is not allowed on the plan.
  This prevents combo questions like "what is GST and TDS?" from bypassing the
  TDS gate because GST was matched first.
* detect_category() (single-string, backward-compat) still exists for callers
  that expect one category string (e.g. subscription_service.check_category).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Optional

from fastapi import Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db_service.database import get_async_db
from src.shared.security import get_current_user_email
from src.subscription_service.constants import TIER_CONFIG
from src.subscription_service.schemas import UsageSnapshot


def _error(status_code: int, code: str, message: str, detail: dict) -> JSONResponse:
    """Return a JSON error response in the required format."""
    return JSONResponse(
        status_code=status_code,
        content={"error": code, "message": message, "detail": detail},
    )


# ---------------------------------------------------------------------------
# Category patterns
# ---------------------------------------------------------------------------

# Each entry: category_name -> compiled regex.
# IMPORTANT: TDS and ROC are checked first so they cannot be swallowed by the
# broader income-tax / general bucket.
_CATEGORY_PATTERNS: dict[str, re.Pattern[str]] = {
    "TDS": re.compile(
        r"\b("
        r"tds|tax deducted at source|tax deduction at source|"
        r"tds return|tds filing|tds certificate|"
        r"form 16|form 16a|form 16b|form 26q|"
        r"tds rate|tds deduction|tds refund|tds challan|tds payment|"
        r"tds on salary|tds on rent|tds on professional fees|tds on contractor|"
        r"tan number|tan registration|"
        r"section 192|section 194|section 195|section 206"
        r")\b",
        re.IGNORECASE,
    ),
    "ROC": re.compile(
        r"\b("
        r"roc|registrar of companies|mca filing|mca portal|"
        r"annual return|aoc-4|mgt-7|dir-3|form inc|"
        r"company registration|company annual filing|roc compliance|roc annual|"
        r"din|director identification|company incorporation|"
        r"memorandum of association|articles of association|"
        r"charge registration|roc return|companies act"
        r")\b",
        re.IGNORECASE,
    ),
    "GST": re.compile(
        r"\b("
        r"gst|goods and services tax|gstin|"
        r"gst return|gstr|gst filing|gst registration|gst invoice|"
        r"gst input credit|itc|gst refund|gst rate|"
        r"cgst|sgst|igst|ugst|gst portal|gst number|gst exemption|"
        r"reverse charge|rcm|gst audit|composition scheme"
        r")\b",
        re.IGNORECASE,
    ),
    "INCOME_TAX": re.compile(
        r"\b("
        r"income tax|itr|income tax return|tax rebate|tax slab|tax exemption|"
        r"80c|80d|80g|hra exemption|standard deduction|capital gains|"
        r"advance tax|self assessment tax|tax planning|tax saving|"
        r"old regime|new regime|"
        r"form 26as|annual information statement|ais|tax audit|44ab|presumptive tax|"
        r"section 80|section 10|section 24|section 54"
        r")\b",
        re.IGNORECASE,
    ),
}

# Ordered precedence: highest priority first
_CATEGORY_PRECEDENCE: list[str] = ["TDS", "ROC", "GST", "INCOME_TAX"]

# Human-readable display names for error messages
_CATEGORY_DISPLAY: dict[str, str] = {
    "TDS": "TDS",
    "ROC": "ROC / company filing",
    "GST": "GST",
    "INCOME_TAX": "Income Tax",
    "GENERAL": "General",
}


# ---------------------------------------------------------------------------
# Public detection API
# ---------------------------------------------------------------------------


def detect_all_categories(question: str) -> list[str]:
    """Return all tax categories found in the input question."""
    q = question or ""
    found = [cat for cat in _CATEGORY_PRECEDENCE if _CATEGORY_PATTERNS[cat].search(q)]

    # Heuristic: treat "income"/"incometax" as Income Tax in tax-context questions.
    # This fixes mixed prompts like "income and roc" while avoiding generic non-tax usage.
    ql = q.lower()
    if "INCOME_TAX" not in found:
        has_income_hint = ("incometax" in ql) or ("income-tax" in ql) or bool(re.search(r"\bincome\b", ql))
        has_tax_context = any(k in ql for k in ("tax", "itr", "gst", "tds", "roc"))
        if has_income_hint and has_tax_context:
            found.append("INCOME_TAX")

    return found if found else ["GENERAL"]


def detect_category(question: str) -> str:
    """Return a single highest-priority category (backward-compatible shim)."""
    try:
        from src.category_service.application.category_service import (
            detect_category as _svc_detect,
        )

        result = (_svc_detect(question) or "").strip().upper()
        if result in _CATEGORY_PATTERNS or result == "GENERAL":
            return result
    except Exception:
        pass

    cats = detect_all_categories(question)
    for p in _CATEGORY_PRECEDENCE:
        if p in cats:
            return p
    return "GENERAL"


async def _get_user_row_by_email(db: AsyncSession, email: str) -> Optional[dict]:
    """Fetch the user row needed for subscription enforcement by email."""
    result = await db.execute(
        text(
            """
            SELECT
              id,
              email,
              subscription,
              req_used_today,
              req_reset_at,
              token_used_month,
              token_reset_at,
              plan_started_at,
              plan_expires_at
            FROM users
            WHERE email = :email
            LIMIT 1
            """
        ),
        {"email": email},
    )
    row = result.mappings().first()
    return dict(row) if row else None


async def _apply_resets_if_needed(db: AsyncSession, user_id: int) -> None:
    """Apply daily/monthly counter resets if the stored reset date is stale.

    Resets happen on the next request after a period boundary — not only via
    cron — so counters are always correct even if the scheduler missed a run.
    """
    today = date.today()
    month_start = date(today.year, today.month, 1)

    # Daily reset: req_used_today -> 0 when req_reset_at < today
    await db.execute(
        text(
            """
            UPDATE users
            SET
              req_used_today = CASE WHEN req_reset_at < :today THEN 0 ELSE req_used_today END,
              req_reset_at   = CASE WHEN req_reset_at < :today THEN :today ELSE req_reset_at END
            WHERE id = :user_id
            """
        ),
        {"today": today, "user_id": user_id},
    )

    # Monthly reset: token_used_month -> 0 when token_reset_at is in a past month
    await db.execute(
        text(
            """
            UPDATE users
            SET
              token_used_month = CASE
                WHEN date_trunc('month', CAST(token_reset_at AS timestamp)) <> date_trunc('month', CAST(:month_start AS timestamp))
                THEN 0 ELSE token_used_month END,
              token_reset_at   = CASE
                WHEN date_trunc('month', CAST(token_reset_at AS timestamp)) <> date_trunc('month', CAST(:month_start AS timestamp))
                THEN :month_start ELSE token_reset_at END
            WHERE id = :user_id
            """
        ),
        {"month_start": month_start, "user_id": user_id},
    )

    # Align plan_expires_at to next calendar-month boundary for paid plans
    await db.execute(
        text(
            """
            UPDATE users
            SET plan_expires_at = date_trunc('month', NOW()) + interval '1 month'
            WHERE id = :user_id
              AND subscription IN ('pro', 'enterprise')
              AND (plan_expires_at IS NULL OR plan_expires_at < NOW())
            """
        ),
        {"user_id": user_id},
    )


async def check_limits(
    db: AsyncSession = Depends(get_async_db),
    email: Optional[str] = Depends(get_current_user_email),
) -> UsageSnapshot | JSONResponse:
    """Enforce daily request limit and monthly token budget.

    Returns ``UsageSnapshot`` on success or ``JSONResponse`` (401/429) on failure.
    """
    if not email:
        return _error(
            401,
            "auth_required",
            "Authentication required. Use cookie or Authorization: Bearer token.",
            {},
        )

    user = await _get_user_row_by_email(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    await _apply_resets_if_needed(db, user_id=int(user["id"]))
    await db.commit()

    # Re-fetch after potential resets
    user = await _get_user_row_by_email(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    plan = (user.get("subscription") or "free").strip().lower()
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])

    req_limit = int(cfg.get("requests_per_day", 0))
    tokens_limit = int(cfg.get("tokens_per_month", 0))

    req_used_today = int(user.get("req_used_today") or 0)
    tokens_used_month = int(user.get("token_used_month") or 0)

    if req_limit != -1 and req_used_today >= req_limit:
        return _error(
            429,
            "daily_limit_exceeded",
            "Daily request limit reached. Try again tomorrow or upgrade your plan.",
            {"req_used_today": req_used_today, "req_limit_day": req_limit, "plan": plan},
        )

    tokens_remaining = tokens_limit - tokens_used_month if tokens_limit != -1 else 2**63 - 1
    if tokens_limit != -1 and tokens_remaining <= 0:
        return _error(
            429,
            "token_budget_exhausted",
            "Monthly token budget exhausted. Try again next month or upgrade your plan.",
            {"tokens_used_month": tokens_used_month, "tokens_limit_month": tokens_limit, "plan": plan},
        )

    budget_warning = bool(tokens_limit != -1 and tokens_remaining < 20_000)
    req_remaining = (req_limit - req_used_today) if req_limit != -1 else 2**31 - 1

    today = date.today()
    month_start = date(today.year, today.month, 1)
    return UsageSnapshot(
        user_id=str(email),
        email=email,
        plan=plan,  # type: ignore[arg-type]
        req_used_today=req_used_today,
        req_limit_day=req_limit,
        tokens_used_month=tokens_used_month,
        tokens_limit_month=tokens_limit,
        tokens_remaining=max(0, int(tokens_remaining)) if tokens_limit != -1 else int(tokens_remaining),
        budget_warning=budget_warning,
        req_remaining=max(0, int(req_remaining)) if req_limit != -1 else int(req_remaining),
        today=today,
        month_start=month_start,
    )


async def check_category(
    question: str,
    usage: UsageSnapshot | JSONResponse = Depends(check_limits),
) -> UsageSnapshot | JSONResponse:
    """Guard blocked categories and languages for the current plan.

    Multi-category enforcement
    --------------------------
    A single question can span multiple tax domains. The rule is:

        Block the request if ANY detected category is not allowed for the plan.

    This means a free user cannot bypass the TDS block by asking
    "what is GST and TDS?" — both categories are detected, TDS is not in the
    free allowlist, and the request is rejected with a clear error.
    """
    # Propagate upstream auth / rate-limit errors immediately
    if isinstance(usage, JSONResponse):
        return usage

    plan = usage.plan
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])

    # 1) Detect all categories
    detected_categories = detect_all_categories(question)

    # 2) Category enforcement
    categories_allowed = cfg.get("categories_allowed")
    if categories_allowed == "all":
        pass
    elif isinstance(categories_allowed, list):
        allowed_upper = [str(c).strip().upper() for c in categories_allowed]
        blocked = [cat for cat in detected_categories if cat not in allowed_upper]
        if blocked:
            blocked_display = [_CATEGORY_DISPLAY.get(c, c) for c in blocked]
            blocked_str = " and ".join(blocked_display)
            user_msg = f"{blocked_str} questions are available on the Pro plan and above. Please upgrade to continue."
            return _error(
                403,
                "category_blocked",
                user_msg,
                {
                    "detected_categories": detected_categories,
                    "blocked_categories": blocked,
                    "plan": plan,
                    "allowed_categories": allowed_upper,
                    "upgrade_url": "/pricing",
                },
            )
    else:
        # Defensive fallback for malformed config.
        if plan == "free":
            blocked = [c for c in detected_categories if c not in ("GST", "INCOME_TAX", "GENERAL")]
            if blocked:
                blocked_str = " and ".join(_CATEGORY_DISPLAY.get(c, c) for c in blocked)
                return _error(
                    403,
                    "category_blocked",
                    f"{blocked_str} questions require an upgrade to Pro.",
                    {"blocked_categories": blocked, "plan": plan, "upgrade_url": "/pricing"},
                )

    # 3) Language enforcement
    languages_allowed = cfg.get("languages")
    if languages_allowed != "all":
        q = question or ""
        contains_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in q)
        contains_devanagari = any("\u0900" <= ch <= "\u097F" for ch in q)

        if contains_tamil or contains_devanagari:
            if isinstance(languages_allowed, list):
                tamil_ok = "ta" in languages_allowed
                hindi_ok = "hi" in languages_allowed
                if (contains_tamil and not tamil_ok) or (contains_devanagari and not hindi_ok):
                    lang_name = "Tamil" if contains_tamil else "Hindi"
                    return _error(
                        403,
                        "language_blocked",
                        f"{lang_name} queries require an upgrade to Pro.",
                        {"plan": plan, "upgrade_url": "/pricing"},
                    )
            else:
                return _error(
                    403,
                    "language_blocked",
                    "Tamil/Hindi queries require an upgrade to Pro.",
                    {"plan": plan, "upgrade_url": "/pricing"},
                )

    return usage

