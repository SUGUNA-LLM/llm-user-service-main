import sqlalchemy
from src.db_service.database import engine

def force_migration():
    sql = """
    ALTER TABLE query_responses 
    ALTER COLUMN retrieved_context_ids TYPE TEXT[] 
    USING retrieved_context_ids::TEXT[];
    """
    try:
        with engine.begin() as conn: # engine.begin() auto-commits!
            print("Executing ALTER TABLE...")
            conn.execute(sqlalchemy.text(sql))
            print("Success!")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    force_migration()
