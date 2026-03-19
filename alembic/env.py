"""Alembic environment (async-compatible) for Fintax.

This env.py is written to work with SQLAlchemy async engines and your
project settings.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig
from typing import Optional

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from src.shared.config import settings
from src.db_service.database import Base

# Ensure models are imported so they are registered on Base.metadata
from src.db_service import models as _db_models  # noqa: F401
from src.subscription_service import models as _subscription_models  # noqa: F401


config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _make_async_url() -> str:
    """Return an asyncpg SQLAlchemy URL derived from settings.DATABASE_URL."""
    url = settings.DATABASE_URL
    async_url = (
        url.replace("postgresql://", "postgresql+asyncpg://", 1)
        .replace("postgresql+psycopg2://", "postgresql+asyncpg://", 1)
    )
    if not async_url.startswith("postgresql+asyncpg://"):
        async_url = "postgresql+asyncpg://" + async_url.split("://", 1)[-1]
    return async_url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _make_async_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Configure Alembic context and run migrations."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Run migrations in 'online' mode using AsyncEngine."""
    connectable: AsyncEngine = create_async_engine(
        _make_async_url(),
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as async_conn:
        await async_conn.run_sync(do_run_migrations)

    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())

