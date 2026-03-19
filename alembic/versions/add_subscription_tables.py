"""add subscription tables

Revision ID: add_subscription_tables
Revises: 
Create Date: 2026-03-18

This migration:
- Adds subscription/usage columns to existing `users` table (ADD ONLY).
- Creates `subscriptions`, `payments`, `token_usage` tables.

Notes:
- The repo currently doesn't ship full Alembic env/config; this file is provided
  per your requirement and can be integrated into your Alembic setup.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = "add_subscription_tables"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Apply schema changes for subscription system."""
    # -------------------------------------------------------------------------
    # PART A — ALTER users (ADD only)
    # -------------------------------------------------------------------------
    op.execute(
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

    # -------------------------------------------------------------------------
    # PART B — Create new tables
    # -------------------------------------------------------------------------
    op.execute(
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
    op.execute("CREATE INDEX IF NOT EXISTS idx_sub_user_id ON subscriptions(user_id);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS payments (
          id SERIAL PRIMARY KEY,
          user_id INTEGER NOT NULL REFERENCES users(id),
          order_id TEXT UNIQUE NOT NULL,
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
    op.execute("CREATE INDEX IF NOT EXISTS idx_pay_user_id ON payments(user_id);")
    op.execute("CREATE INDEX IF NOT EXISTS idx_pay_order_id ON payments(order_id);")

    op.execute(
        """
        CREATE TABLE IF NOT EXISTS token_usage (
          id SERIAL PRIMARY KEY,
          user_id INTEGER NOT NULL REFERENCES users(id),
          date DATE NOT NULL DEFAULT CURRENT_DATE,
          requests INTEGER NOT NULL DEFAULT 0,
          tokens_in BIGINT NOT NULL DEFAULT 0,
          tokens_out BIGINT NOT NULL DEFAULT 0,
          cost_paise INTEGER NOT NULL DEFAULT 0,
          UNIQUE(user_id, date)
        );
        """
    )


def downgrade() -> None:
    """Downgrade is intentionally non-destructive (no drops) per requirement."""
    # Requirement says never drop; keeping downgrade as a no-op.
    pass

