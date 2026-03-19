"""Subscription and payment operations (mock gateway by default)."""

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

    async def create_order(self, user_id: int, plan: str) -> CreateOrderResult:
        """Create a payment order row and return order details.

        Args:
            user_id: Internal users.id (integer).
            plan: 'pro' or 'enterprise'.

        Returns:
            CreateOrderResult containing order_id and pricing.
        """
        plan = (plan or "").strip().lower()
        if plan not in ("pro", "enterprise"):
            raise ValueError("invalid_plan")

        order_id = f"order_{uuid.uuid4().hex[:18]}"
        amount = int(PLAN_PRICING_PAISE[plan])  # type: ignore[index]

        await self._db.execute(
            text(
                """
                INSERT INTO payments (user_id, order_id, plan, amount, currency, status, gateway)
                VALUES (:user_id, :order_id, :plan, :amount, :currency, 'created', 'mock')
                """
            ),
            {
                "user_id": user_id,
                "order_id": order_id,
                "plan": plan,
                "amount": amount,
                "currency": PLAN_CURRENCY,
            },
        )
        await self._db.commit()

        return CreateOrderResult(order_id=order_id, amount=amount, currency=PLAN_CURRENCY, plan=plan)

    async def confirm_order(self, user_id: int, order_id: str) -> dict[str, Any]:
        """Confirm a payment order and activate the plan for the user.

        Mock gateway behavior: always success for orders in 'created' status.

        Returns:
            Dict with keys: status, plan, message
        """
        order_id = (order_id or "").strip()
        if not order_id:
            raise ValueError("invalid_order_id")

        payment = await self._db.execute(
            text(
                """
                SELECT id, plan, amount, status, payment_id
                FROM payments
                WHERE order_id = :order_id AND user_id = :user_id
                LIMIT 1
                """
            ),
            {"order_id": order_id, "user_id": user_id},
        )
        row = payment.mappings().first()
        if not row:
            raise LookupError("order_not_found")

        if (row.get("status") or "").lower() == "paid":
            raise RuntimeError("already_paid")

        plan = (row.get("plan") or "").strip().lower()
        amount = int(row.get("amount") or 0)
        payment_id = row.get("payment_id") or f"pay_{uuid.uuid4().hex[:18]}"

        now = datetime.utcnow()
        expires_at: Optional[datetime] = None
        duration_days = DEFAULT_PLAN_DURATION_DAYS.get(plan) if plan in DEFAULT_PLAN_DURATION_DAYS else None
        if duration_days is not None:
            expires_at = now + timedelta(days=int(duration_days))

        # 1) Mark payment paid.
        await self._db.execute(
            text(
                """
                UPDATE payments
                SET status = 'paid',
                    payment_id = :payment_id,
                    paid_at = NOW()
                WHERE order_id = :order_id AND user_id = :user_id
                """
            ),
            {"order_id": order_id, "user_id": user_id, "payment_id": payment_id},
        )

        # 2) Update user subscription + reset counters on upgrade.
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
                WHERE id = :user_id
                """
            ),
            {"plan": plan, "user_id": user_id, "expires_at": expires_at},
        )

        # 3) Insert subscription history record (one row per activation event).
        await self._db.execute(
            text(
                """
                INSERT INTO subscriptions (user_id, plan, status, amount, payment_id, order_id, started_at, expires_at)
                VALUES (:user_id, :plan, 'active', :amount, :payment_id, :order_id, NOW(), :expires_at)
                """
            ),
            {
                "user_id": user_id,
                "plan": plan,
                "amount": amount,
                "payment_id": payment_id,
                "order_id": order_id,
                "expires_at": expires_at,
            },
        )

        await self._db.commit()

        return {"status": "paid", "plan": plan, "message": "Subscription activated successfully."}

    async def cancel(self, user_id: int) -> None:
        """Cancel current paid plan and downgrade user to free."""
        # Set current plan to free; keep history in subscriptions table.
        await self._db.execute(
            text(
                """
                UPDATE users
                SET subscription = 'free',
                    plan_expires_at = NULL
                WHERE id = :user_id
                """
            ),
            {"user_id": user_id},
        )

        # Insert a subscription record for cancellation.
        await self._db.execute(
            text(
                """
                INSERT INTO subscriptions (user_id, plan, status, amount, started_at)
                VALUES (:user_id, 'free', 'cancelled', 0, NOW())
                """
            ),
            {"user_id": user_id},
        )
        await self._db.commit()

