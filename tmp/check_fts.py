import os
import sys
from sqlalchemy import text

# Add current directory to path
sys.path.append('.')

from src.db_service.database import engine

def check_fts():
    with engine.connect() as conn:
        for table in ['docs_chunks', 'book_chunks']:
            print(f"Checking {table}...")
            res = conn.execute(text(f"SELECT column_name FROM information_schema.columns WHERE table_name = '{table}'"))
            cols = [r[0] for r in res]
            print(f"Columns: {cols}")
            if 'fts_vector' in cols:
                print(f"✅ fts_vector exists in {table}")
            else:
                print(f"❌ fts_vector MISSING in {table}")

if __name__ == "__main__":
    check_fts()
