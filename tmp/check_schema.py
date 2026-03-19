import os
import sys
from sqlalchemy import text

# Add current directory to path
sys.path.append('.')

from src.db_service.database import engine

def list_tables():
    with engine.connect() as conn:
        res = conn.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"))
        tables = [r[0] for r in res]
        print(f"TABLES_LIST: {','.join(tables)}")
        for t in tables:
            print(f"--- TABLE: {t} ---")
            col_res = conn.execute(text(f"SELECT column_name FROM information_schema.columns WHERE table_name = '{t}'"))
            cols = [c[0] for c in col_res]
            print(f"COLUMNS: {','.join(cols)}")

if __name__ == "__main__":
    list_tables()
