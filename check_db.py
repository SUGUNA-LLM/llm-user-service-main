from src.db_service.database import SessionLocal
from src.db_service import models
from sqlalchemy import text

db = SessionLocal()
try:
    print("--- User Queries ---")
    queries = db.query(models.UserQuery).order_by(models.UserQuery.id.desc()).limit(1).all()
    for q in queries:
        print(f"ID: {q.id}, Text: {q.query_text}, Session: {q.session_id}")

    print("\n--- Query Responses ---")
    responses = db.query(models.QueryResponse).order_by(models.QueryResponse.id.desc()).limit(1).all()
    for r in responses:
        print(f"ID: {r.id}, QueryID: {r.query_id}, Text: {r.response_text}, ContextIDs: {r.retrieved_context_ids}")

finally:
    db.close()
