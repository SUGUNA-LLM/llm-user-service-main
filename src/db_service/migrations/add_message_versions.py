"""
Migration: add message_versions table for per-message edit version history (Pro/Enterprise).

Safe to run multiple times.
"""
import logging
from sqlalchemy import text

logger = logging.getLogger("fintax")


SQL_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS message_versions (
  id                SERIAL PRIMARY KEY,
  message_id         INTEGER NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
  version_number     INTEGER NOT NULL DEFAULT 1,
  raw_html_content   TEXT NOT NULL,
  plain_text_content TEXT NOT NULL,
  created_at         TIMESTAMP NOT NULL DEFAULT NOW()
);
"""

SQL_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_message_versions_msg
  ON message_versions(message_id, version_number DESC);
"""


def run(engine) -> bool:
    with engine.connect() as conn:
        try:
            conn.execute(text(SQL_CREATE_TABLE))
            conn.commit()
            logger.info("message_versions table created/verified.")
        except Exception as e:
            logger.warning("message_versions migration table step: %s", e)
            conn.rollback()
        try:
            conn.execute(text(SQL_CREATE_INDEX))
            conn.commit()
            logger.info("message_versions index created/verified.")
        except Exception as e:
            logger.warning("message_versions migration index step: %s", e)
            conn.rollback()
    return True

