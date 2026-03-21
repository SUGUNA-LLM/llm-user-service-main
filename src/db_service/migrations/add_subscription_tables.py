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


def _column_is_integer(conn, table: str, column: str = "user_id") -> bool:
    row = conn.execute(
        text(
            """
            SELECT data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = :t
              AND column_name = :c
            """
        ),
        {"t": table, "c": column},
    ).fetchone()
    return bool(row and str(row[0]).lower() in ("integer", "bigint", "smallint"))


def _column_exists(conn, table: str, column: str) -> bool:
    row = conn.execute(
        text(
            """
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = :t
              AND column_name = :c
            """
        ),
        {"t": table, "c": column},
    ).fetchone()
    return row is not None


def _drop_fk_on_column(conn, table: str, column: str = "user_id") -> None:
    rows = conn.execute(
        text(
            """
            SELECT tc.constraint_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.key_column_usage kcu
              ON tc.constraint_name = kcu.constraint_name
             AND tc.table_schema = kcu.table_schema
            WHERE tc.table_schema = 'public'
              AND tc.table_name = :t
              AND tc.constraint_type = 'FOREIGN KEY'
              AND kcu.column_name = :c
            """
        ),
        {"t": table, "c": column},
    ).fetchall()
    for (cname,) in rows:
        conn.execute(text(f'ALTER TABLE "{table}" DROP CONSTRAINT IF EXISTS "{cname}"'))


def _migrate_table_user_id_int_to_email(
    conn,
    table: str,
    drop_unique_constraints: list[str] | None = None,
) -> None:
    """Convert table.user_id from INTEGER (users.id) to VARCHAR (users.email).

    PostgreSQL does not allow subqueries inside ALTER COLUMN ... USING (...), so we use a
    temporary column + UPDATE ... FROM users + drop/rename (idempotent when already VARCHAR).
    """
    if not _column_is_integer(conn, table, "user_id"):
        return

    mig_col = "_fintax_mig_user_email"
    logger.info("Migrating %s.user_id from integer -> email (users.email)", table)

    conn.execute(
        text(
            f"""
            DELETE FROM {table} t
            WHERE NOT EXISTS (SELECT 1 FROM users u WHERE u.id = t.user_id)
            """
        )
    )
    for cname in drop_unique_constraints or []:
        conn.execute(text(f'ALTER TABLE "{table}" DROP CONSTRAINT IF EXISTS "{cname}"'))

    _drop_fk_on_column(conn, table, "user_id")

    if _column_exists(conn, table, mig_col):
        conn.execute(text(f'ALTER TABLE "{table}" DROP COLUMN "{mig_col}"'))

    conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{mig_col}" VARCHAR(255)'))
    conn.execute(
        text(
            f"""
            UPDATE "{table}" t
            SET "{mig_col}" = u.email
            FROM users u
            WHERE u.id = t.user_id
            """
        )
    )
    conn.execute(text(f'DELETE FROM "{table}" t WHERE t."{mig_col}" IS NULL'))
    conn.execute(text(f'ALTER TABLE "{table}" DROP COLUMN user_id'))
    conn.execute(text(f'ALTER TABLE "{table}" RENAME COLUMN "{mig_col}" TO user_id'))
    conn.execute(text(f'ALTER TABLE "{table}" ALTER COLUMN user_id SET NOT NULL'))


def _migrate_subscription_user_id_to_email(conn) -> None:
    """Convert subscriptions/payments/token_usage.user_id from INTEGER (users.id) to VARCHAR (users.email).

    Idempotent: only runs when user_id is still an integer type.
    """
    _migrate_table_user_id_int_to_email(conn, "token_usage", ["uq_token_usage_user_date"])
    conn.execute(
        text(
            """
            DO $$
            BEGIN
              IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'uq_token_usage_user_date'
              ) THEN
                ALTER TABLE token_usage
                ADD CONSTRAINT uq_token_usage_user_date UNIQUE (user_id, date);
              END IF;
            END $$;
            """
        )
    )
    conn.execute(
        text(
            """
            DO $$
            BEGIN
              IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'fk_token_usage_user_email'
              ) THEN
                ALTER TABLE token_usage
                ADD CONSTRAINT fk_token_usage_user_email
                FOREIGN KEY (user_id) REFERENCES users(email) ON DELETE CASCADE;
              END IF;
            END $$;
            """
        )
    )

    _migrate_table_user_id_int_to_email(conn, "payments", None)
    conn.execute(
        text(
            """
            DO $$
            BEGIN
              IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'fk_payments_user_email'
              ) THEN
                ALTER TABLE payments
                ADD CONSTRAINT fk_payments_user_email
                FOREIGN KEY (user_id) REFERENCES users(email) ON DELETE CASCADE;
              END IF;
            END $$;
            """
        )
    )

    _migrate_table_user_id_int_to_email(conn, "subscriptions", None)
    conn.execute(
        text(
            """
            DO $$
            BEGIN
              IF NOT EXISTS (
                SELECT 1 FROM pg_constraint WHERE conname = 'fk_subscriptions_user_email'
              ) THEN
                ALTER TABLE subscriptions
                ADD CONSTRAINT fk_subscriptions_user_email
                FOREIGN KEY (user_id) REFERENCES users(email) ON DELETE CASCADE;
              END IF;
            END $$;
            """
        )
    )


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
                      user_id VARCHAR(255) NOT NULL REFERENCES users(email) ON DELETE CASCADE,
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
                      user_id VARCHAR(255) NOT NULL REFERENCES users(email) ON DELETE CASCADE,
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
                      user_id VARCHAR(255) NOT NULL REFERENCES users(email) ON DELETE CASCADE,
                      date DATE NOT NULL DEFAULT CURRENT_DATE,
                      requests INTEGER NOT NULL DEFAULT 0,
                      tokens_in BIGINT NOT NULL DEFAULT 0,
                      tokens_out BIGINT NOT NULL DEFAULT 0,
                      cost_paise INTEGER NOT NULL DEFAULT 0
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

            # Migrate legacy INTEGER user_id (users.id) -> VARCHAR email (users.email) if needed.
            _migrate_subscription_user_id_to_email(conn)

            # Backfill calendar-month expiry (monthly token budget boundary = 1st of next month, not +30 days).
            conn.execute(
                text(
                    """
                    UPDATE subscriptions
                    SET expires_at = date_trunc('month', started_at) + interval '1 month'
                    WHERE expires_at IS NULL
                      AND started_at IS NOT NULL;
                    """
                )
            )
            conn.execute(
                text(
                    """
                    UPDATE users
                    SET plan_expires_at = date_trunc('month', plan_started_at) + interval '1 month'
                    WHERE subscription IN ('pro', 'enterprise')
                      AND plan_expires_at IS NULL
                      AND plan_started_at IS NOT NULL;
                    """
                )
            )

            conn.commit()
        logger.info("✅ Subscription tables/users columns ensured (idempotent)")
        return True
    except Exception as e:
        logger.error("❌ Subscription schema startup migration failed: %s", e, exc_info=True)
        return False

