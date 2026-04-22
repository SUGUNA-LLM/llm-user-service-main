"""Pydantic schemas for subscription and payment endpoints."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


PlanUpgradable = Literal["pro", "enterprise"]
PlanName = Literal["free", "pro", "enterprise"]


class ErrorResponse(BaseModel):
    """Standard error response format for subscription APIs."""

    error: str
    message: str
    detail: Dict[str, Any] = Field(default_factory=dict)


class CreateOrderRequest(BaseModel):
    """Request body for creating a payment order."""

    plan: PlanUpgradable

    @field_validator("plan")
    @classmethod
    def validate_plan(cls, v: str) -> str:
        """Validate that only upgradeable plans can be ordered."""
        if v not in ("pro", "enterprise"):
            raise ValueError("plan must be 'pro' or 'enterprise'")
        return v


class CreateOrderResponse(BaseModel):
    """Response body for create-order endpoint."""

    order_id: str
    amount: int
    currency: str
    plan: PlanName


class ConfirmOrderRequest(BaseModel):
    """Request body for confirming a payment order."""

    order_id: str

    @field_validator("order_id")
    @classmethod
    def validate_order_id(cls, v: str) -> str:
        """Validate order_id is non-empty."""
        v = (v or "").strip()
        if not v:
            raise ValueError("order_id must not be empty")
        return v


class ConfirmOrderResponse(BaseModel):
    """Response body for confirm endpoint."""

    status: str
    plan: PlanName
    payment_id: Optional[str] = None
    expires_at: Optional[datetime] = None
    message: str


class SubscriptionStatusResponse(BaseModel):
    """Response body for subscription status endpoint."""

    plan: PlanName
    tokens_used_month: int
    tokens_limit_month: int
    tokens_remaining: int
    pct_tokens_used: float
    budget_warning: bool
    resets_on: str
    max_input_tokens: int
    max_output_tokens: int
    requests_per_minute: int = 0
    tokens_per_minute: int = 0
    plan_expires_at: Optional[datetime]
    categories_allowed: Any = None
    languages: Any = None


class SubscriptionHistoryItem(BaseModel):
    """Subscription history record."""

    id: int
    plan: PlanName
    status: str
    amount: int
    order_id: Optional[str]
    payment_id: Optional[str]
    started_at: datetime
    expires_at: Optional[datetime]
    created_at: datetime


class CancelSubscriptionResponse(BaseModel):
    """Response body for cancel endpoint."""

    status: Literal["cancelled"]
    plan: Literal["free"]


class PlanInfo(BaseModel):
    """Public plan listing entry."""

    plan: PlanName
    amount: int
    currency: str
    features: Dict[str, Any]


class PlansResponse(BaseModel):
    """Public response listing plans."""

    plans: List[PlanInfo]


class UsageSnapshot(BaseModel):
    """Internal helper schema for limits enforcement response from dependencies."""

    user_id: str  # login email (same as token_usage / subscriptions user_id)
    email: str
    plan: PlanName
    tokens_used_month: int
    tokens_limit_month: int
    tokens_remaining: int
    budget_remaining: int = 0
    budget_pct_used: float = 0.0
    budget_warning: bool
    today: date
    month_start: date


class EnterpriseSupportRequest(BaseModel):
    """Request body for creating an enterprise support ticket."""

    subject: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)


class EnterpriseSupportResponse(BaseModel):
    """Response body for enterprise support ticket creation."""

    ticket_id: str
    status: str
    message: str

