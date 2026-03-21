"""SQLAlchemy models for subscription system (async-ready).

These models share the project's declarative `Base` from `src.db_service.database`.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Column,
    Date,
    ForeignKey,
    Index,
    Integer,
    String,
    TIMESTAMP,
    UniqueConstraint,
    text,
)
from sqlalchemy.sql import func

from src.db_service.database import Base


class Subscription(Base):
    """Represents a historical subscription record for a user."""

    __tablename__ = "subscriptions"

    id = Column(Integer, primary_key=True)
    # user_id = login email (matches users.email); FK for referential integrity.
    user_id = Column(String(255), ForeignKey("users.email", ondelete="CASCADE"), nullable=False)
    plan = Column(String, nullable=False)  # free | pro | enterprise
    status = Column(String, nullable=False, server_default=text("'active'"))  # active | expired | cancelled
    amount = Column(Integer, nullable=False, server_default=text("0"))  # paise
    payment_id = Column(String, nullable=True)
    order_id = Column(String, nullable=True)

    started_at = Column(TIMESTAMP, nullable=False, server_default=func.now())
    expires_at = Column(TIMESTAMP, nullable=True)
    created_at = Column(TIMESTAMP, nullable=False, server_default=func.now())

    __table_args__ = (Index("idx_sub_user_id", "user_id"),)


class Payment(Base):
    """Payment record for subscription purchase (mock/razorpay)."""

    __tablename__ = "payments"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    order_id = Column(String, nullable=False, unique=True)
    payment_id = Column(String, nullable=True)
    plan = Column(String, nullable=False)
    amount = Column(Integer, nullable=False)  # paise
    currency = Column(String, nullable=False, server_default=text("'INR'"))
    status = Column(String, nullable=False, server_default=text("'created'"))  # created | paid | failed
    gateway = Column(String, nullable=False, server_default=text("'mock'"))  # mock | razorpay
    created_at = Column(TIMESTAMP, nullable=False, server_default=func.now())
    paid_at = Column(TIMESTAMP, nullable=True)

    __table_args__ = (
        Index("idx_pay_user_id", "user_id"),
        Index("idx_pay_order_id", "order_id"),
    )


class TokenUsage(Base):
    """Daily token/request usage ledger for analytics and enforcement."""

    __tablename__ = "token_usage"

    id = Column(Integer, primary_key=True)
    user_id = Column(String(255), ForeignKey("users.email", ondelete="CASCADE"), nullable=False)
    date = Column(Date, nullable=False, server_default=text("CURRENT_DATE"))
    requests = Column(Integer, nullable=False, server_default=text("0"))
    tokens_in = Column(BigInteger, nullable=False, server_default=text("0"))
    tokens_out = Column(BigInteger, nullable=False, server_default=text("0"))
    cost_paise = Column(Integer, nullable=False, server_default=text("0"))

    __table_args__ = (UniqueConstraint("user_id", "date", name="uq_token_usage_user_date"),)

