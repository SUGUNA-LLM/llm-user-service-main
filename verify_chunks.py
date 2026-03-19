from src.db_service.database import SessionLocal
from sqlalchemy import text
import json

def verify_chunks():
    db = SessionLocal()
    try:
        print("🔍 Verifying docs_chunks (Top 2)...")
        docs = db.execute(text("SELECT id, chunk_text, chunk_metadata, chunk_hash FROM docs_chunks LIMIT 2")).fetchall()
        for d in docs:
            print(f"- ID: {d.id}")
            print(f"  Hash: {d.chunk_hash}")
            print(f"  Meta: {d.chunk_metadata}")
            print(f"  Text: {d.chunk_text[:100]}...\n")
            
        print("-" * 50)
        
        print("🔍 Verifying book_chunks (Top 2)...")
        books = db.execute(text("SELECT id, chunk_text, chunk_metadata, chunk_hash FROM book_chunks LIMIT 2")).fetchall()
        for b in books:
            print(f"- ID: {b.id}")
            print(f"  Hash: {b.chunk_hash}")
            print(f"  Meta: {b.chunk_metadata}")
            print(f"  Text: {b.chunk_text[:100]}...\n")
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    verify_chunks()
