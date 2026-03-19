import sys
import os
from sqlalchemy import text
from src.db_service.database import engine

def apply_migration():
    migration_file = os.path.join("src", "db_service", "migrations", "unified_rag_refactor.sql")
    if not os.path.exists(migration_file):
        print(f"❌ Migration file not found: {migration_file}")
        sys.exit(1)

    print(f"🚀 Reading migration from {migration_file}...")
    with open(migration_file, "r") as f:
        sql = f.read()

    # Split by semicolon to execute one by one (optional, but safer for some statements)
    # However, postgres handles multi-statement strings well.
    
    print("💎 Connecting to database...")
    try:
        with engine.connect() as conn:
            print("📜 Executing migration script...")
            # We use text() to wrap the SQL
            # Note: multi-statement execution depends on the driver. Psycopg2 supports it.
            conn.execute(text(sql))
            conn.commit()
            print("✅ Migration applied successfully!")
    except Exception as e:
        print(f"❌ Migration failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    apply_migration()
