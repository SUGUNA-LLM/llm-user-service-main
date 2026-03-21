"""Token usage tracking and counter reset logic.

All DB operations are async and use raw SQL for atomic increments.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class TokenUsageUpdate:
    """Parameters for recording usage after an LLM call."""

    user_email: str
    total_tokens: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_paise: int = 0
    usage_date: Optional[date] = None


class TokenService:
    """Service responsible for atomic usage tracking and bulk resets."""

    def __init__(self, db: AsyncSession):
        self._db = db

    async def track_usage(self, update: TokenUsageUpdate) -> None:
        """Atomically increment user counters and upsert into token_usage.

        This method MUST be called after the LLM call completes to ensure answers
        are not cut off due to budget checks.
        """
        usage_date = update.usage_date or date.today()
        total = int(update.total_tokens or 0)
        tokens_in = int(update.prompt_tokens or 0)
        tokens_out = int(update.completion_tokens or 0)
        cost = int(update.cost_paise or 0)

        # 1) Atomic counters increment on users table (NO read-then-write).
        await self._db.execute(
            text(
                """
                UPDATE users
                SET
                  req_used_today = req_used_today + 1,
                  token_used_month = token_used_month + :total_tokens
                WHERE email = :user_email
                """
            ),
            {"user_email": update.user_email, "total_tokens": total},
        )

        # 2) Upsert into token_usage (daily ledger).
        await self._db.execute(
            text(
                """
                INSERT INTO token_usage (user_id, date, requests, tokens_in, tokens_out, cost_paise)
                VALUES (:user_email, :usage_date, 1, :tokens_in, :tokens_out, :cost_paise)
                ON CONFLICT (user_id, date) DO UPDATE SET
                  requests   = token_usage.requests + 1,
                  tokens_in  = token_usage.tokens_in + EXCLUDED.tokens_in,
                  tokens_out = token_usage.tokens_out + EXCLUDED.tokens_out,
                  cost_paise = token_usage.cost_paise + EXCLUDED.cost_paise
                """
            ),
            {
                "user_email": update.user_email,
                "usage_date": usage_date,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "cost_paise": cost,
            },
        )

        await self._db.commit()

    async def reset_daily_all_users(self) -> int:
        """Reset `req_used_today` for all users (no carry over)."""
        result = await self._db.execute(
            text(
                """
                UPDATE users
                SET req_used_today = 0,
                    req_reset_at = CURRENT_DATE
                """
            )
        )
        await self._db.commit()
        return int(getattr(result, "rowcount", 0) or 0)

    async def reset_monthly_all_users(self) -> int:
        """Reset `token_used_month` for all users (no carry over)."""
        result = await self._db.execute(
            text(
                """
                UPDATE users
                SET token_used_month = 0,
                    token_reset_at = date_trunc('month', NOW())::date
                """
            )
        )
        await self._db.commit()
        return int(getattr(result, "rowcount", 0) or 0)

