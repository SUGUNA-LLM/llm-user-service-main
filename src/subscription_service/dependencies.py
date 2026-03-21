"""FastAPI dependencies for subscription enforcement.

These dependencies are designed to be used by async endpoints (AsyncSession).
They do NOT modify your JWT/auth implementation; they only read the current user
email via `src.shared.security.get_current_user_email`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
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

    This follows the rule: reset happens on the next request, not only via cron.
    """
    today = date.today()
    month_start = date(today.year, today.month, 1)
    # Daily reset: if req_reset_at < today -> reset req_used_today, set req_reset_at=today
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
    # Monthly reset: if token_reset_at is not in this month -> reset token_used_month, set token_reset_at=month_start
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
    # Keep plan_expires_at aligned with calendar-month token budget (next 1st of month), not a stale past date.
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
    """Enforce daily request limit and monthly token budget for current user.

    Returns:
      - `UsageSnapshot` on success (to be used by route handlers), OR
      - `JSONResponse` on failure (401/429) in required error format.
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
        # Budget exhausted -> block NOW (this is "next request" behavior relative to tracking).
        return _error(
            429,
            "token_budget_exhausted",
            "Monthly token budget exhausted. Try again next month or upgrade your plan.",
            {"tokens_used_month": tokens_used_month, "tokens_limit_month": tokens_limit, "plan": plan},
        )

    budget_warning = bool(tokens_limit != -1 and tokens_remaining < 20000)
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
    usage: UsageSnapshot = Depends(check_limits),
) -> UsageSnapshot | JSONResponse:
    """Guard blocked categories and languages for free tier.

    This dependency is intentionally pure (no DB writes); it enforces business rules
    after limits are checked and resets applied.
    """
    if isinstance(usage, JSONResponse):
        return usage

    plan = usage.plan
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])

    # Category detection: try existing category_service; fallback keyword rules.
    category = "GENERAL"
    try:
        from src.category_service.application.category_service import detect_category

        category = detect_category(question)
    except Exception:
        q = (question or "").lower()
        if "gst" in q:
            category = "GST"
        elif ("income tax" in q) or ("itr" in q) or ("tax rebate" in q):
            category = "INCOME_TAX"
        elif "tds" in q:
            category = "TDS"
        elif ("roc" in q) or ("company filing" in q) or ("roc annual filing" in q):
            category = "ROC"

    categories_allowed = cfg.get("categories_allowed")
    if categories_allowed != "all" and isinstance(categories_allowed, list):
        if category not in categories_allowed:
            return _error(
                403,
                "category_blocked",
                "This category requires an upgrade to Pro.",
                {"category": category, "plan": plan},
            )

    # Language enforcement (simple heuristic based on Unicode ranges/keywords).
    # Free users: Tamil/Hindi -> 403
    if plan == "free":
        q = question or ""
        contains_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in q)
        contains_devanagari = any("\u0900" <= ch <= "\u097F" for ch in q)
        if contains_tamil or contains_devanagari:
            return _error(
                403,
                "language_blocked",
                "Tamil/Hindi queries require an upgrade to Pro.",
                {"plan": plan},
            )

    # Attach category info for downstream (non-breaking: just add to detail-like fields)
    # Caller can still use UsageSnapshot fields for remaining budgets.
    return usage

