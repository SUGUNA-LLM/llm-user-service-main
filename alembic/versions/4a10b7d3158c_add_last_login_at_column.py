"""add last_login_at column

Revision ID: 4a10b7d3158c
Revises: 84619ddebba5
Create Date: 2026-04-02 12:07:14.289783
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '4a10b7d3158c'
down_revision: Union[str, Sequence[str], None] = '84619ddebba5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        'users',
        sa.Column('last_login_at', sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column('users', 'last_login_at')