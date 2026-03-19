import os
import sys
from sqlalchemy import text

# Add current directory to path
sys.path.append('.')

from src.db_service.database import engine

def get_cols(table):
    with engine.connect() as conn:
        res = conn.execute(text(f"SELECT column_name FROM information_schema.columns WHERE table_name = '{table}'"))
        cols = [r[0] for r in res]
        print(f"COLS_{table}:")
        for c in cols:
            print(f"- {c}")

if __name__ == "__main__":
    get_cols('docs_chunks')
    get_cols('book_chunks')
