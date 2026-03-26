"""
Migration: add session_edit_history table for edit version history (Pro/Enterprise).

Safe to run multiple times.
"""
import logging
from sqlalchemy import text

logger = logging.getLogger("fintax")


SQL_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS session_edit_history (
  id             SERIAL PRIMARY KEY,
  session_id     VARCHAR(100) NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
  user_id        VARCHAR(100) NOT NULL,
  query_id       INTEGER NOT NULL REFERENCES user_queries(id) ON DELETE CASCADE,
  version_number INTEGER NOT NULL DEFAULT 1,
  question       TEXT NOT NULL,
  answer         TEXT NOT NULL,
  edited_at      TIMESTAMP NOT NULL DEFAULT NOW()
);
"""

SQL_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_edit_history_session
  ON session_edit_history(session_id, user_id, version_number DESC);
"""


def run(engine) -> bool:
    with engine.connect() as conn:
        try:
            conn.execute(text(SQL_CREATE_TABLE))
            conn.commit()
            logger.info("session_edit_history table created/verified.")
        except Exception as e:
            logger.warning("session_edit_history migration table step: %s", e)
            conn.rollback()
        try:
            conn.execute(text(SQL_CREATE_INDEX))
            conn.commit()
            logger.info("session_edit_history index created/verified.")
        except Exception as e:
            logger.warning("session_edit_history migration index step: %s", e)
            conn.rollback()
    return True

