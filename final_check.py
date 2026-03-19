from src.db_service.database import engine
from sqlalchemy import text

def check():
    q = """
    SELECT table_name, column_name, udt_name 
    FROM information_schema.columns 
    WHERE table_name IN ('query_responses', 'docs_chunks', 'book_chunks') 
      AND column_name IN ('retrieved_context_ids', 'chunk_hash', 'fts_vector')
    """
    with engine.connect() as conn:
        res = conn.execute(text(q)).fetchall()
        for row in res:
            print(f"{row[0]}.{row[1]} = {row[2]}")

if __name__ == "__main__":
    check()
