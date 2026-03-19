import os
import sys
from sqlalchemy import inspect

# Add current directory to path
sys.path.append('.')

from src.db_service.database import engine

def list_columns(table_name):
    inspector = inspect(engine)
    columns = [c['name'] for c in inspector.get_columns(table_name)]
    print(f"COLUMNS FOR {table_name}:")
    for col in columns:
        print(f" - {col}")

if __name__ == "__main__":
    list_columns("docs_chunks")
    print("-" * 20)
    list_columns("book_chunks")
