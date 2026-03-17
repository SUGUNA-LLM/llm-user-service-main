import sys
import os
import logging

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from sqlalchemy import text
from db_service.database import SessionLocal

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("migration")

def migrate_automated():
    db = SessionLocal()
    try:
        logger.info("Starting database migration for AUTOMATED PostgreSQL FTS...")
        
        # 1. Drop existing column if it's not generated (safer to just drop/recreate)
        logger.info("Dropping existing 'search_vector' column...")
        db.execute(text("ALTER TABLE document_chunks DROP COLUMN IF EXISTS search_vector;"))
        db.commit()
        
        # 2. Add AUTOMATED search_vector column
        logger.info("Adding AUTOMATED 'search_vector' column...")
        db.execute(text("""
            ALTER TABLE document_chunks 
            ADD COLUMN search_vector tsvector 
            GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED;
        """))
        db.commit()
        
        # 3. Create GIN index
        logger.info("Creating GIN index on 'search_vector'...")
        db.execute(text("CREATE INDEX IF NOT EXISTS idx_document_chunks_search ON document_chunks USING GIN(search_vector);"))
        db.commit()
        
        logger.info("Automation migration completed successfully!")
    except Exception as e:
        logger.error(f"Migration failed: {e}")
        db.rollback()
        sys.exit(1)
    finally:
        db.close()

if __name__ == "__main__":
    migrate_automated()
