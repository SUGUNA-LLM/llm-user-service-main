from sqlalchemy import text
from src.db_service.database import engine

def verify_schema():
    queries = [
        ("Column type for query_responses.retrieved_context_ids", 
         "SELECT udt_name FROM information_schema.columns WHERE table_name = 'query_responses' AND column_name = 'retrieved_context_ids'"),
        ("Existence of docs_chunks.chunk_hash", 
         "SELECT column_name FROM information_schema.columns WHERE table_name = 'docs_chunks' AND column_name = 'chunk_hash'"),
        ("Existence of book_chunks.chunk_hash", 
         "SELECT column_name FROM information_schema.columns WHERE table_name = 'book_chunks' AND column_name = 'chunk_hash'")
    ]
    
    with engine.connect() as conn:
        for description, query in queries:
            result = conn.execute(text(query)).fetchone()
            print(f"{description}: {result[0] if result else '❌ NOT FOUND'}")

if __name__ == "__main__":
    verify_schema()
