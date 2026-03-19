"""
Startup migration helper: add subscription columns and tables.

This project already runs a few "startup migrations" from `src/main.py`
without requiring Alembic to be executed in dev environments.

This helper:
- Adds the required columns to `users` (ADD COLUMN IF NOT EXISTS).
- Creates `subscriptions`, `payments`, `token_usage` tables (IF NOT EXISTS).
- Creates required indexes and unique constraints (IF NOT EXISTS).

It is safe to run multiple times and should NEVER fail on already-migrated DBs.
"""

from __future__ import annotations

import logging
from sqlalchemy import text

logger = logging.getLogger("fintax")


def run_add_subscription_tables(engine) -> bool:
    """Apply subscription schema changes using idempotent SQL."""
    try:
        with engine.connect() as conn:
            # PART A — users columns (ADD only)
            conn.execute(
                text(
                    """
                    ALTER TABLE users
                      ADD COLUMN IF NOT EXISTS subscription TEXT NOT NULL DEFAULT 'free',
                      ADD COLUMN IF NOT EXISTS req_used_today INTEGER NOT NULL DEFAULT 0,
                      ADD COLUMN IF NOT EXISTS req_reset_at DATE NOT NULL DEFAULT CURRENT_DATE,
                      ADD COLUMN IF NOT EXISTS token_used_month BIGINT NOT NULL DEFAULT 0,
                      ADD COLUMN IF NOT EXISTS token_reset_at DATE NOT NULL DEFAULT CURRENT_DATE,
                      ADD COLUMN IF NOT EXISTS plan_started_at TIMESTAMP NULL,
                      ADD COLUMN IF NOT EXISTS plan_expires_at TIMESTAMP NULL;
                    """
                )
            )

            # Ensure sane defaults for new registrations.
            # If ORM insert doesn't specify these columns, DB defaults should populate them.
            conn.execute(text("ALTER TABLE users ALTER COLUMN plan_started_at SET DEFAULT NOW();"))
            conn.execute(text("ALTER TABLE users ALTER COLUMN plan_expires_at SET DEFAULT NULL;"))

            # Backfill existing rows so the UI doesn't show NULL for plan dates.
            # Free plan: started_at = now (best available without a historical created_at).
            conn.execute(
                text(
                    """
                    UPDATE users
                    SET plan_started_at = COALESCE(plan_started_at, NOW())
                    WHERE plan_started_at IS NULL;
                    """
                )
            )

            # PART B — subscriptions
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS subscriptions (
                      id SERIAL PRIMARY KEY,
                      user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                      plan TEXT NOT NULL,
                      status TEXT NOT NULL DEFAULT 'active',
                      amount INTEGER NOT NULL DEFAULT 0,
                      payment_id TEXT NULL,
                      order_id TEXT NULL,
                      started_at TIMESTAMP NOT NULL DEFAULT NOW(),
                      expires_at TIMESTAMP NULL,
                      created_at TIMESTAMP NOT NULL DEFAULT NOW()
                    );
                    """
                )
            )
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_sub_user_id ON subscriptions(user_id);"))

            # PART C — payments
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS payments (
                      id SERIAL PRIMARY KEY,
                      user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                      order_id TEXT NOT NULL,
                      payment_id TEXT NULL,
                      plan TEXT NOT NULL,
                      amount INTEGER NOT NULL,
                      currency TEXT NOT NULL DEFAULT 'INR',
                      status TEXT NOT NULL DEFAULT 'created',
                      gateway TEXT NOT NULL DEFAULT 'mock',
                      created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                      paid_at TIMESTAMP NULL
                    );
                    """
                )
            )
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_pay_user_id ON payments(user_id);"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_pay_order_id ON payments(order_id);"))
            # Unique constraint: payments(order_id)
            conn.execute(
                text(
                    """
                    DO $$
                    BEGIN
                      IF NOT EXISTS (
                        SELECT 1
                        FROM pg_constraint
                        WHERE conname = 'uq_payments_order_id'
                      ) THEN
                        ALTER TABLE payments
                        ADD CONSTRAINT uq_payments_order_id UNIQUE (order_id);
                      END IF;
                    END $$;
                    """
                )
            )

            # PART D — token_usage
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS token_usage (
                      id SERIAL PRIMARY KEY,
                      user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                      date DATE NOT NULL DEFAULT CURRENT_DATE,
                      requests INTEGER NOT NULL DEFAULT 0,
                      tokens_in BIGINT NOT NULL DEFAULT 0,
                      tokens_out BIGINT NOT NULL DEFAULT 0,
                      cost_paise INTEGER NOT NULL DEFAULT 0,
                      UNIQUE(user_id, date)
                    );
                    """
                )
            )
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_tok_user_date ON token_usage(user_id, date);"))

            # Ensure UNIQUE(token_usage.user_id, token_usage.date) exists even if table pre-existed.
            conn.execute(
                text(
                    """
                    DO $$
                    BEGIN
                      IF NOT EXISTS (
                        SELECT 1
                        FROM pg_constraint
                        WHERE conname = 'uq_token_usage_user_date'
                      ) THEN
                        ALTER TABLE token_usage
                        ADD CONSTRAINT uq_token_usage_user_date UNIQUE (user_id, date);
                      END IF;
                    END $$;
                    """
                )
            )

            conn.commit()
        logger.info("✅ Subscription tables/users columns ensured (idempotent)")
        return True
    except Exception as e:
        logger.error("❌ Subscription schema startup migration failed: %s", e, exc_info=True)
        return False

