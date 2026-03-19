"""Fintax subscription tables and users columns (safe).

# HOW TO RUN:
# Step 1: alembic upgrade head
# Step 2: verify in pgAdmin using verify_migration.sql
# Step 3 (if rollback needed): alembic downgrade -1
# Step 4 (if alembic fails): run rollback_if_needed.sql in pgAdmin
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect


# revision identifiers, used by Alembic.
revision = "001_add_subscription"
down_revision = None
branch_labels = None
depends_on = None


def column_exists(table_name: str, column_name: str) -> bool:
    """Return True if column exists on table."""
    bind = op.get_bind()
    inspector = inspect(bind)
    columns = [c["name"] for c in inspector.get_columns(table_name)]
    return column_name in columns


def table_exists(table_name: str) -> bool:
    """Return True if table exists."""
    bind = op.get_bind()
    inspector = inspect(bind)
    return table_name in inspector.get_table_names()


def index_exists(index_name: str, table_name: str) -> bool:
    """Return True if an index exists on a table."""
    bind = op.get_bind()
    inspector = inspect(bind)
    indexes = [i["name"] for i in inspector.get_indexes(table_name)]
    return index_name in indexes


def unique_constraint_exists(constraint_name: str, table_name: str) -> bool:
    """Return True if a unique constraint exists on a table."""
    bind = op.get_bind()
    inspector = inspect(bind)
    names = [uc.get("name") for uc in inspector.get_unique_constraints(table_name)]
    expected = op.f(constraint_name)
    return constraint_name in names or expected in names


def fk_exists(fk_name: str, table_name: str) -> bool:
    """Return True if a foreign key constraint exists on a table."""
    bind = op.get_bind()
    inspector = inspect(bind)
    names = [fk.get("name") for fk in inspector.get_foreign_keys(table_name)]
    expected = op.f(fk_name)
    return fk_name in names or expected in names


def upgrade() -> None:
    """Apply schema changes."""
    # -------------------------------------------------------------------------
    # 1) Add columns to users table (ADD only)
    # -------------------------------------------------------------------------
    if not column_exists("users", "subscription"):
        op.add_column(
            "users",
            sa.Column("subscription", sa.Text(), nullable=False, server_default=sa.text("'free'")),
        )
    if not column_exists("users", "req_used_today"):
        op.add_column(
            "users",
            sa.Column("req_used_today", sa.Integer(), nullable=False, server_default=sa.text("0")),
        )
    if not column_exists("users", "req_reset_at"):
        op.add_column(
            "users",
            sa.Column("req_reset_at", sa.Date(), nullable=False, server_default=sa.text("CURRENT_DATE")),
        )
    if not column_exists("users", "token_used_month"):
        op.add_column(
            "users",
            sa.Column("token_used_month", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
        )
    if not column_exists("users", "token_reset_at"):
        op.add_column(
            "users",
            sa.Column("token_reset_at", sa.Date(), nullable=False, server_default=sa.text("CURRENT_DATE")),
        )
    if not column_exists("users", "plan_started_at"):
        op.add_column("users", sa.Column("plan_started_at", sa.TIMESTAMP(), nullable=True))
    if not column_exists("users", "plan_expires_at"):
        op.add_column("users", sa.Column("plan_expires_at", sa.TIMESTAMP(), nullable=True))

    # -------------------------------------------------------------------------
    # 2) Create subscriptions table
    # -------------------------------------------------------------------------
    if not table_exists("subscriptions"):
        op.create_table(
            "subscriptions",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("plan", sa.Text(), nullable=False),
            sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'active'")),
            sa.Column("amount", sa.Integer(), nullable=False, server_default=sa.text("0")),
            sa.Column("payment_id", sa.Text(), nullable=True),
            sa.Column("order_id", sa.Text(), nullable=True),
            sa.Column("started_at", sa.TIMESTAMP(), nullable=False, server_default=sa.text("NOW()")),
            sa.Column("expires_at", sa.TIMESTAMP(), nullable=True),
            sa.Column("created_at", sa.TIMESTAMP(), nullable=False, server_default=sa.text("NOW()")),
        )

    # -------------------------------------------------------------------------
    # 3) Create payments table
    # -------------------------------------------------------------------------
    if not table_exists("payments"):
        op.create_table(
            "payments",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("order_id", sa.Text(), nullable=False),
            sa.Column("payment_id", sa.Text(), nullable=True),
            sa.Column("plan", sa.Text(), nullable=False),
            sa.Column("amount", sa.Integer(), nullable=False),
            sa.Column("currency", sa.Text(), nullable=False, server_default=sa.text("'INR'")),
            sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'created'")),
            sa.Column("gateway", sa.Text(), nullable=False, server_default=sa.text("'mock'")),
            sa.Column("created_at", sa.TIMESTAMP(), nullable=False, server_default=sa.text("NOW()")),
            sa.Column("paid_at", sa.TIMESTAMP(), nullable=True),
        )

    # -------------------------------------------------------------------------
    # 4) Create token_usage table
    # -------------------------------------------------------------------------
    if not table_exists("token_usage"):
        op.create_table(
            "token_usage",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("date", sa.Date(), nullable=False, server_default=sa.text("CURRENT_DATE")),
            sa.Column("requests", sa.Integer(), nullable=False, server_default=sa.text("0")),
            sa.Column("tokens_in", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
            sa.Column("tokens_out", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
            sa.Column("cost_paise", sa.Integer(), nullable=False, server_default=sa.text("0")),
        )

    # -------------------------------------------------------------------------
    # 5) Create all indexes
    # -------------------------------------------------------------------------
    if table_exists("subscriptions") and not index_exists("idx_sub_user_id", "subscriptions"):
        op.create_index("idx_sub_user_id", "subscriptions", ["user_id"])
    if table_exists("payments") and not index_exists("idx_pay_user_id", "payments"):
        op.create_index("idx_pay_user_id", "payments", ["user_id"])
    if table_exists("payments") and not index_exists("idx_pay_order_id", "payments"):
        op.create_index("idx_pay_order_id", "payments", ["order_id"])
    if table_exists("token_usage") and not index_exists("idx_tok_user_date", "token_usage"):
        op.create_index("idx_tok_user_date", "token_usage", ["user_id", "date"])

    # -------------------------------------------------------------------------
    # 6) Create all unique constraints (and FKs AFTER tables exist)
    # -------------------------------------------------------------------------
    # Foreign keys (created after tables)
    if table_exists("subscriptions") and not fk_exists("fk_subscriptions_user_id_users", "subscriptions"):
        op.create_foreign_key(
            op.f("fk_subscriptions_user_id_users"),
            "subscriptions",
            "users",
            ["user_id"],
            ["id"],
            ondelete="CASCADE",
        )
    if table_exists("payments") and not fk_exists("fk_payments_user_id_users", "payments"):
        op.create_foreign_key(
            op.f("fk_payments_user_id_users"),
            "payments",
            "users",
            ["user_id"],
            ["id"],
            ondelete="CASCADE",
        )
    if table_exists("token_usage") and not fk_exists("fk_token_usage_user_id_users", "token_usage"):
        op.create_foreign_key(
            op.f("fk_token_usage_user_id_users"),
            "token_usage",
            "users",
            ["user_id"],
            ["id"],
            ondelete="CASCADE",
        )

    # Unique constraints
    if table_exists("payments") and not unique_constraint_exists("uq_payments_order_id", "payments"):
        op.create_unique_constraint(op.f("uq_payments_order_id"), "payments", ["order_id"])
    if table_exists("token_usage") and not unique_constraint_exists("uq_token_usage_user_date", "token_usage"):
        op.create_unique_constraint(op.f("uq_token_usage_user_date"), "token_usage", ["user_id", "date"])


def downgrade() -> None:
    """Fully reverse upgrade() safely (IF EXISTS everywhere)."""
    # 1) Drop unique constraints (IF EXISTS)
    op.execute("ALTER TABLE payments DROP CONSTRAINT IF EXISTS uq_payments_order_id;")
    op.execute(f"ALTER TABLE payments DROP CONSTRAINT IF EXISTS {op.f('uq_payments_order_id')};")
    op.execute("ALTER TABLE token_usage DROP CONSTRAINT IF EXISTS uq_token_usage_user_date;")
    op.execute(f"ALTER TABLE token_usage DROP CONSTRAINT IF EXISTS {op.f('uq_token_usage_user_date')};")

    # Drop foreign keys (IF EXISTS)
    op.execute("ALTER TABLE subscriptions DROP CONSTRAINT IF EXISTS fk_subscriptions_user_id_users;")
    op.execute(f"ALTER TABLE subscriptions DROP CONSTRAINT IF EXISTS {op.f('fk_subscriptions_user_id_users')};")
    op.execute("ALTER TABLE payments DROP CONSTRAINT IF EXISTS fk_payments_user_id_users;")
    op.execute(f"ALTER TABLE payments DROP CONSTRAINT IF EXISTS {op.f('fk_payments_user_id_users')};")
    op.execute("ALTER TABLE token_usage DROP CONSTRAINT IF EXISTS fk_token_usage_user_id_users;")
    op.execute(f"ALTER TABLE token_usage DROP CONSTRAINT IF EXISTS {op.f('fk_token_usage_user_id_users')};")

    # 2) Drop indexes (IF EXISTS)
    op.execute("DROP INDEX IF EXISTS idx_tok_user_date;")
    op.execute("DROP INDEX IF EXISTS idx_pay_order_id;")
    op.execute("DROP INDEX IF EXISTS idx_pay_user_id;")
    op.execute("DROP INDEX IF EXISTS idx_sub_user_id;")

    # 3) Drop token_usage table (IF EXISTS)
    op.execute("DROP TABLE IF EXISTS token_usage;")

    # 4) Drop payments table (IF EXISTS)
    op.execute("DROP TABLE IF EXISTS payments;")

    # 5) Drop subscriptions table (IF EXISTS)
    op.execute("DROP TABLE IF EXISTS subscriptions;")

    # 6) Drop columns from users (IF EXISTS)
    if column_exists("users", "plan_expires_at"):
        op.drop_column("users", "plan_expires_at")
    if column_exists("users", "plan_started_at"):
        op.drop_column("users", "plan_started_at")
    if column_exists("users", "token_reset_at"):
        op.drop_column("users", "token_reset_at")
    if column_exists("users", "token_used_month"):
        op.drop_column("users", "token_used_month")
    if column_exists("users", "req_reset_at"):
        op.drop_column("users", "req_reset_at")
    if column_exists("users", "req_used_today"):
        op.drop_column("users", "req_used_today")
    if column_exists("users", "subscription"):
        op.drop_column("users", "subscription")

