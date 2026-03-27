"""Subscription and payment operations (mock gateway by default).

This module previously existed but may be missing in some environments.
It is imported by `src.subscription_service.api.routes`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.subscription_service.constants import (
    DEFAULT_PLAN_DURATION_DAYS,
    PLAN_CURRENCY,
    PLAN_PRICING_PAISE,
    TIER_CONFIG,
    next_calendar_month_start_utc,
)


@dataclass(frozen=True)
class CreateOrderResult:
    """Result returned after creating a payment order."""

    order_id: str
    amount: int
    currency: str
    plan: str


class SubscriptionService:
    """Service for payment flow and subscription activation."""

    def __init__(self, db: AsyncSession):
        self._db = db

    async def create_order(self, user_email: str, plan: str) -> CreateOrderResult:
        """Create a payment order row and return order details."""
        plan = (plan or "").strip().lower()
        if plan not in ("pro", "enterprise"):
            raise ValueError("invalid_plan")

        # Spec: order_ + 12 random chars
        order_id = f"order_{uuid.uuid4().hex[:12]}"
        amount = int(PLAN_PRICING_PAISE[plan])  # type: ignore[index]

        await self._db.execute(
            text(
                """
                INSERT INTO payments (user_id, order_id, plan, amount, currency, status, gateway)
                VALUES (:user_email, :order_id, :plan, :amount, :currency, 'created', 'mock')
                """
            ),
            {
                "user_email": user_email,
                "order_id": order_id,
                "plan": plan,
                "amount": amount,
                "currency": PLAN_CURRENCY,
            },
        )
        await self._db.commit()
        return CreateOrderResult(order_id=order_id, amount=amount, currency=PLAN_CURRENCY, plan=plan)

    async def confirm_order(self, user_email: str, order_id: str) -> dict[str, Any]:
        """Confirm a payment order and activate the plan for the user (mock success)."""
        order_id = (order_id or "").strip()
        if not order_id:
            raise ValueError("invalid_order_id")

        try:
            payment = await self._db.execute(
                text(
                    """
                    SELECT id, plan, amount, status, payment_id
                    FROM payments
                    WHERE order_id = :order_id AND user_id = :user_email
                    LIMIT 1
                    """
                ),
                {"order_id": order_id, "user_email": user_email},
            )
            row = payment.mappings().first()
            if not row:
                raise LookupError("order_not_found")

            if (row.get("status") or "").lower() == "paid":
                raise RuntimeError("already_paid")

            plan = (row.get("plan") or "").strip().lower()
            amount = int(row.get("amount") or 0)
            payment_id = row.get("payment_id") or f"pay_{uuid.uuid4().hex[:16]}"

            now = datetime.utcnow()
            expires_at: Optional[datetime] = None
            duration_days = DEFAULT_PLAN_DURATION_DAYS.get(plan) if plan in DEFAULT_PLAN_DURATION_DAYS else None
            if duration_days is not None:
                # Optional fixed-length plan (e.g. annual); overrides calendar-month boundary.
                expires_at = now + timedelta(days=int(duration_days))
            elif plan in ("pro", "enterprise"):
                # Monthly token budget = calendar month; next reset at 1st of next month (not +30 days).
                expires_at = next_calendar_month_start_utc(now)

            # 1) Update payments
            await self._db.execute(
                text(
                    """
                    UPDATE payments
                    SET status = 'paid',
                        payment_id = :payment_id,
                        paid_at = NOW()
                    WHERE order_id = :order_id AND user_id = :user_email
                    """
                ),
                {"order_id": order_id, "user_email": user_email, "payment_id": payment_id},
            )

            # 2) Insert subscription history record
            await self._db.execute(
                text(
                    """
                    INSERT INTO subscriptions (user_id, plan, status, amount, payment_id, order_id, started_at, expires_at)
                    VALUES (:user_email, :plan, 'active', :amount, :payment_id, :order_id, NOW(), :expires_at)
                    """
                ),
                {
                    "user_email": user_email,
                    "plan": plan,
                    "amount": amount,
                    "payment_id": payment_id,
                    "order_id": order_id,
                    "expires_at": expires_at,
                },
            )

            # 3) Update users (reset counters on upgrade)
            await self._db.execute(
                text(
                    """
                    UPDATE users
                    SET
                      subscription = :plan,
                      req_used_today = 0,
                      token_used_month = 0,
                      req_reset_at = CURRENT_DATE,
                      token_reset_at = date_trunc('month', NOW())::date,
                      plan_started_at = NOW(),
                      plan_expires_at = :expires_at
                    WHERE email = :user_email
                    """
                ),
                {"plan": plan, "user_email": user_email, "expires_at": expires_at},
            )

            await self._db.commit()
            return {
                "status": "activated",
                "plan": plan,
                "payment_id": payment_id,
                "expires_at": expires_at,
                "message": "Pro plan activated successfully!" if plan == "pro" else "Subscription activated successfully.",
            }
        except Exception:
            await self._db.rollback()
            raise

    async def cancel(self, user_email: str) -> None:
        """Cancel current paid plan and downgrade user to free."""
        await self._db.execute(
            text(
                """
                UPDATE users
                SET subscription = 'free',
                    plan_expires_at = NULL
                WHERE email = :user_email
                """
            ),
            {"user_email": user_email},
        )
        await self._db.execute(
            text(
                """
                INSERT INTO subscriptions (user_id, plan, status, amount, started_at)
                VALUES (:user_email, 'free', 'cancelled', 0, NOW())
                """
            ),
            {"user_email": user_email},
        )
        await self._db.commit()

    async def create_support_ticket(self, user_email: str, subject: str, message: str) -> str:
        """Create a mock priority support ticket (Enterprise feature)."""
        ticket_id = f"ticket_ent_{uuid.uuid4().hex[:8]}"
        # Normally this would insert into a support_tickets table or call an external CRM API.
        # We will mock it here.
        return ticket_id


class CategoryBlockedError(Exception):
    """Raised when a category is blocked for the current plan."""

    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        super().__init__(payload.get("message") or "Category blocked")


_CATEGORY_DISPLAY: dict[str, str] = {
    "TDS": "TDS",
    "ROC": "ROC / company filing",
    "GST": "GST",
    "INCOME_TAX": "Income Tax",
    "GENERAL": "General",
}


def check_category(categories: str | list[str], user_subscription: str) -> None:
    """Check whether the plan allows all detected categories.

    Accepts either a single category string (backward-compatible) or a list
    of category strings from multi-category detection.
    """
    plan = (user_subscription or "free").strip().lower()
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])
    categories_allowed = cfg.get("categories_allowed", [])

    # Enterprise (or any plan with unrestricted categories)
    if categories_allowed == "all":
        return

    # Normalise input to category list while preserving backward compatibility.
    if isinstance(categories, str):
        cats = [categories.strip().upper()] if categories.strip() else ["GENERAL"]
    else:
        cats = [str(c).strip().upper() for c in categories] if categories else ["GENERAL"]

    if isinstance(categories_allowed, list):
        allowed_list = [str(x).strip().upper() for x in categories_allowed]
    else:
        # Unknown config shape: default to conservative allow-list.
        allowed_list = ["GENERAL"]

    blocked = [c for c in cats if c not in allowed_list]
    if blocked:
        blocked_display = [_CATEGORY_DISPLAY.get(c, c) for c in blocked]
        blocked_str = " and ".join(blocked_display)
        msg = f"{blocked_str} questions are available on the Pro plan and above. Please upgrade to continue."
        payload = {
            "error": "category_blocked",
            "blocked_categories": blocked,
            "plan": plan,
            "message": msg,
            "upgrade_url": "/pricing",
        }
        raise CategoryBlockedError(payload)
