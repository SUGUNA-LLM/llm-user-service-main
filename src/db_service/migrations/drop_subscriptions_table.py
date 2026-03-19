"""
Migration helper: Drop *legacy* `subscriptions` table if present.

Important:
- Fintax now uses `subscriptions` for the production subscription system.
- This helper must NEVER drop the NEW table schema.
- It will only drop the table if it looks like a legacy schema (missing required columns).
"""

from __future__ import annotations

import logging
from typing import Set

from sqlalchemy import text

logger = logging.getLogger("fintax")


_REQUIRED_NEW_SUBSCRIPTION_COLS: Set[str] = {
    "id",
    "user_id",
    "plan",
    "status",
    "amount",
    "started_at",
    "created_at",
}


def run_drop_subscriptions_table(engine) -> bool:
    """Drop legacy `subscriptions` table if it exists and is NOT the new schema.

    Args:
        engine: SQLAlchemy sync Engine.

    Returns:
        True when the check completes (even if no action taken).
    """
    try:
        with engine.connect() as conn:
            exists = bool(
                conn.execute(
                    text(
                        """
                        SELECT EXISTS (
                          SELECT 1
                          FROM information_schema.tables
                          WHERE table_schema = 'public'
                            AND table_name = 'subscriptions'
                        )
                        """
                    )
                ).scalar()
            )

            if not exists:
                logger.info("✅ subscriptions table not present; nothing to drop")
                conn.commit()
                return True

            cols = conn.execute(
                text(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                      AND table_name = 'subscriptions'
                    """
                )
            ).fetchall()
            col_names = {c[0] for c in cols}

            # If it contains all required columns of the new schema, DO NOT drop.
            if _REQUIRED_NEW_SUBSCRIPTION_COLS.issubset(col_names):
                logger.info("✅ subscriptions table matches new schema; skip legacy drop")
                conn.commit()
                return True

            # Otherwise drop legacy table safely.
            logger.warning("⚠️ Dropping legacy subscriptions table (schema mismatch)")
            conn.execute(text("DROP TABLE IF EXISTS subscriptions CASCADE;"))
            conn.commit()
            logger.info("✅ Legacy subscriptions table dropped")
            return True
    except Exception as e:
        logger.warning("⚠️ Legacy subscriptions drop check failed: %s", e, exc_info=True)
        return False

