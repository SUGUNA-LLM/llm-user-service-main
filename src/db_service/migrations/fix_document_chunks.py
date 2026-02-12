import logging
from sqlalchemy import text, inspect
from src.db_service.database import engine, SessionLocal

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("schema_fix")

def fix_document_chunks_schema():
    """
    Checks if 'folder_assignment' column exists in 'document_chunks'.
    If not, adds it via ALTER TABLE.
    """
    inspector = inspect(engine)
    columns = [col['name'] for col in inspector.get_columns('document_chunks')]
    
    if 'folder_assignment' not in columns:
        logger.info("⚠️ Column 'folder_assignment' missing in 'document_chunks'. Adding it...")
        try:
            with engine.connect() as connection:
                connection.execute(text("ALTER TABLE document_chunks ADD COLUMN folder_assignment VARCHAR(50)"))
                connection.execute(text("CREATE INDEX ix_document_chunks_folder_assignment ON document_chunks (folder_assignment)"))
                connection.commit()
            logger.info("✅ Column 'folder_assignment' added successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to add column: {e}")
    else:
        logger.info("✅ Column 'folder_assignment' already exists.")

if __name__ == "__main__":
    fix_document_chunks_schema()
