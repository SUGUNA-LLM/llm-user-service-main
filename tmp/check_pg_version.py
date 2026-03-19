import sys
from sqlalchemy import text
sys.path.append('.')
from src.db_service.database import engine

def check_version():
    with engine.connect() as conn:
        res = conn.execute(text("SELECT version();"))
        print(res.fetchone()[0])

if __name__ == "__main__":
    check_version()
