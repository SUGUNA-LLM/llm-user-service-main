"""
Migration: create chat_sessions, chat_messages, subscriptions, file_uploads if they do not exist.
Safe to run multiple times (checkfirst=True).
"""
import logging

logger = logging.getLogger("fintax")


def run_tables_migration(engine):
    """Create chat_sessions, chat_messages, subscriptions, file_uploads if missing."""
    from src.db_service.database import Base
    from .. import models

    # Table models (dependencies: user_queries, query_responses must exist first)
    table_models = [
        models.ChatSession,
        models.ChatMessage,
        models.Subscription,
        models.FileUpload,
    ]
    for model in table_models:
        try:
            model.__table__.create(bind=engine, checkfirst=True)
            logger.info("✅ Table ready: %s", model.__tablename__)
        except Exception as e:
            logger.warning("⚠️ Table %s: %s", model.__tablename__, e)
    return True
