import os
import sys
from sqlalchemy import inspect

# Add current directory to path
sys.path.append('.')

from src.db_service.database import engine

def list_columns(table_name):
    inspector = inspect(engine)
    columns = [c['name'] for c in inspector.get_columns(table_name)]
    return columns

if __name__ == "__main__":
    docs_cols = list_columns("docs_chunks")
    book_cols = list_columns("book_chunks")
    print(f"DOCS_COLS: {','.join(docs_cols)}")
    print(f"BOOK_COLS: {','.join(book_cols)}")
