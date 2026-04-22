"""Subscription API routes (async).

All endpoints use AsyncSession and rely on existing JWT auth (email) without modifying it.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db_service.database import get_async_db
from src.shared.security import get_current_user_email
from src.subscription_service.application.subscription_service import SubscriptionService
from src.subscription_service.constants import PLAN_CURRENCY, PLAN_PRICING_PAISE, TIER_CONFIG
from src.subscription_service.dependencies import _apply_resets_if_needed
from src.subscription_service.schemas import (
    CancelSubscriptionResponse,
    ConfirmOrderRequest,
    ConfirmOrderResponse,
    CreateOrderRequest,
    CreateOrderResponse,
    PlansResponse,
    PlanInfo,
    SubscriptionHistoryItem,
    SubscriptionStatusResponse,
    EnterpriseSupportRequest,
    EnterpriseSupportResponse,
)


router = APIRouter(prefix="/subscription", tags=["Subscription"])


def _error(status_code: int, code: str, message: str, detail: dict) -> JSONResponse:
    """Return a JSON error response in the required format."""
    return JSONResponse(
        status_code=status_code,
        content={"error": code, "message": message, "detail": detail},
    )


async def _get_user_id_and_plan(db: AsyncSession, email: str) -> Optional[dict]:
    """Resolve authenticated email to users.id and subscription fields."""
    res = await db.execute(
        text(
            """
            SELECT
              id,
              email,
              subscription,
              token_used_month,
              token_reset_at,
              plan_expires_at
            FROM users
            WHERE email = :email
            LIMIT 1
            """
        ),
        {"email": email},
    )
    row = res.mappings().first()
    return dict(row) if row else None


@router.get("/")
async def subscription_index():
    """Return a small index for the subscription router.

    This prevents confusion when opening `/api/user/subscription/` directly in a browser.
    """
    return {
        "service": "subscription",
        "routes": [
            "GET /api/user/subscription/plans",
            "GET /api/user/subscription/status",
            "GET /api/user/subscription/history",
            "POST /api/user/subscription/create-order",
            "POST /api/user/subscription/confirm",
            "POST /api/user/subscription/cancel",
        ],
    }


@router.post("/create-order", response_model=CreateOrderResponse)
async def create_order(
    body: CreateOrderRequest,
    db: AsyncSession = Depends(get_async_db),
    email: Optional[str] = Depends(get_current_user_email),
):
    """Create a payment order for upgrading plan (mock gateway)."""
    if not email:
        return _error(
            401,
            "auth_required",
            "Authentication required. Use cookie or Authorization: Bearer token.",
            {},
        )

    user = await _get_user_id_and_plan(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    service = SubscriptionService(db)
    try:
        order = await service.create_order(user_email=str(user["email"]), plan=body.plan)
    except ValueError:
        return _error(400, "invalid_plan", "Invalid plan. Only 'pro' or 'enterprise' allowed.", {"plan": body.plan})

    return CreateOrderResponse(order_id=order.order_id, amount=order.amount, currency=order.currency, plan=order.plan)  # type: ignore[arg-type]


@router.post("/confirm", response_model=ConfirmOrderResponse)
async def confirm_order(
    body: ConfirmOrderRequest,
    db: AsyncSession = Depends(get_async_db),
    email: Optional[str] = Depends(get_current_user_email),
):
    """Confirm an order and activate the subscription plan for the user."""
    if not email:
        return _error(
            401,
            "auth_required",
            "Authentication required. Use cookie or Authorization: Bearer token.",
            {},
        )

    user = await _get_user_id_and_plan(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    service = SubscriptionService(db)
    try:
        out = await service.confirm_order(user_email=str(user["email"]), order_id=body.order_id)
    except LookupError:
        return _error(404, "order_not_found", "Order not found.", {"order_id": body.order_id})
    except RuntimeError as e:
        if str(e) == "already_paid":
            return _error(400, "already_paid", "This order is already paid.", {"order_id": body.order_id})
        return _error(400, "payment_error", "Unable to confirm payment.", {"order_id": body.order_id})
    except ValueError:
        return _error(400, "invalid_order_id", "Invalid order_id.", {})

    return ConfirmOrderResponse(
        status=out["status"],
        plan=out["plan"],
        payment_id=out.get("payment_id"),
        expires_at=out.get("expires_at"),
        message=out["message"],
    )  # type: ignore[arg-type]


@router.get("/status", response_model=SubscriptionStatusResponse)
async def subscription_status(
    db: AsyncSession = Depends(get_async_db),
    email: Optional[str] = Depends(get_current_user_email),
):
    """Return subscription status, monthly token quota, and per-minute rate limits."""
    if not email:
        return _error(
            401,
            "auth_required",
            "Authentication required. Use cookie or Authorization: Bearer token.",
            {},
        )

    user = await _get_user_id_and_plan(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    await _apply_resets_if_needed(db, int(user["id"]))
    await db.commit()
    user = await _get_user_id_and_plan(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    plan = (user.get("subscription") or "free").strip().lower()
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])

    tokens_limit = int(cfg.get("tokens_per_month", 0))
    tokens_used_month = int(user.get("token_used_month") or 0)

    tokens_remaining = (tokens_limit - tokens_used_month) if tokens_limit != -1 else 2**63 - 1

    pct_tokens_used = 0.0
    if tokens_limit > 0 and tokens_limit != -1:
        pct_tokens_used = min(100.0, max(0.0, (tokens_used_month / tokens_limit) * 100.0))

    budget_warning = bool(tokens_limit != -1 and tokens_remaining < 50_000)

    today = date.today()
    if today.month == 12:
        next_reset = date(today.year + 1, 1, 1)
    else:
        next_reset = date(today.year, today.month + 1, 1)
    resets_on = next_reset.strftime("%B %d, %Y")

    return SubscriptionStatusResponse(
        plan=plan,  # type: ignore[arg-type]
        tokens_used_month=tokens_used_month,
        tokens_limit_month=tokens_limit,
        tokens_remaining=max(0, int(tokens_remaining)) if tokens_limit != -1 else int(tokens_remaining),
        pct_tokens_used=float(f"{pct_tokens_used:.2f}"),
        budget_warning=budget_warning,
        resets_on=resets_on,
        max_input_tokens=int(cfg.get("max_input_tokens") or 0),
        max_output_tokens=int(cfg.get("max_output_tokens") or 0),
        requests_per_minute=int(cfg.get("requests_per_minute") or 0),
        tokens_per_minute=int(cfg.get("tokens_per_minute") or 0),
        plan_expires_at=user.get("plan_expires_at"),
        categories_allowed=cfg.get("categories_allowed"),
        languages=cfg.get("languages"),
    )


@router.get("/history", response_model=list[SubscriptionHistoryItem])
async def subscription_history(
    db: AsyncSession = Depends(get_async_db),
    email: Optional[str] = Depends(get_current_user_email),
):
    """Return past subscription records for the authenticated user."""
    if not email:
        return _error(
            401,
            "auth_required",
            "Authentication required. Use cookie or Authorization: Bearer token.",
            {},
        )

    user = await _get_user_id_and_plan(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    res = await db.execute(
        text(
            """
            SELECT id, plan, status, amount, order_id, payment_id, started_at, expires_at, created_at
            FROM subscriptions
            WHERE user_id = :user_id
            ORDER BY created_at DESC
            """
        ),
        # subscriptions.user_id is users.email (VARCHAR) as enforced by add_subscription_tables migration
        {"user_id": str(user.get("email") or email)},
    )
    rows = res.mappings().all()
    return [
        SubscriptionHistoryItem(
            id=int(r["id"]),
            plan=(r["plan"] or "free"),
            status=r["status"],
            amount=int(r["amount"] or 0),
            order_id=r.get("order_id"),
            payment_id=r.get("payment_id"),
            started_at=r["started_at"],
            expires_at=r.get("expires_at"),
            created_at=r["created_at"],
        )
        for r in rows
    ]


@router.post("/cancel", response_model=CancelSubscriptionResponse)
async def cancel_subscription(
    db: AsyncSession = Depends(get_async_db),
    email: Optional[str] = Depends(get_current_user_email),
):
    """Cancel current subscription and downgrade to free."""
    if not email:
        return _error(
            401,
            "auth_required",
            "Authentication required. Use cookie or Authorization: Bearer token.",
            {},
        )

    user = await _get_user_id_and_plan(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    service = SubscriptionService(db)
    await service.cancel(user_email=str(user["email"]))

    return CancelSubscriptionResponse(status="cancelled", plan="free")


@router.get("/plans", response_model=PlansResponse)
async def list_plans():
    """Return public plan catalog (no auth required)."""
    plans = []
    for plan_name, features in TIER_CONFIG.items():
        plans.append(
            PlanInfo(
                plan=plan_name,  # type: ignore[arg-type]
                amount=int(PLAN_PRICING_PAISE.get(plan_name, 0)),
                currency=PLAN_CURRENCY,
                features=dict(features),
            )
        )
    return PlansResponse(plans=plans)


@router.get("/config")
async def subscription_config():
    """Return subscription config values used by UI/docs (source of truth)."""
    return {
        "free": {"max_sessions": int(TIER_CONFIG.get("free", {}).get("max_sessions", 0) or 0)},
        "pro": {"max_sessions": int(TIER_CONFIG.get("pro", {}).get("max_sessions", 0) or 0)},
        "enterprise": {"max_sessions": int(TIER_CONFIG.get("enterprise", {}).get("max_sessions", -1) or -1)},
    }


@router.post("/enterprise/support", response_model=EnterpriseSupportResponse)
async def create_enterprise_support_ticket(
    body: EnterpriseSupportRequest,
    db: AsyncSession = Depends(get_async_db),
    email: Optional[str] = Depends(get_current_user_email),
):
    """Create a priority support ticket for Enterprise users."""
    if not email:
        return _error(401, "auth_required", "Authentication required.", {})

    user = await _get_user_id_and_plan(db, email)
    if not user:
        return _error(401, "user_not_found", "Authenticated user not found.", {"email": email})

    plan = (user.get("subscription") or "free").strip().lower()
    if plan != "enterprise":
        return _error(403, "enterprise_required", "Priority support is only available on the Enterprise plan.", {"plan": plan})

    service = SubscriptionService(db)
    ticket_id = await service.create_support_ticket(
        user_email=str(user["email"]),
        subject=body.subject,
        message=body.message
    )

    return EnterpriseSupportResponse(
        ticket_id=ticket_id,
        status="created",
        message="Enterprise priority support ticket created successfully."
    )


