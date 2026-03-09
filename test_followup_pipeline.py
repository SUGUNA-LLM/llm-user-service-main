import asyncio
from src.db_service.database import SessionLocal
from src.followup_service.application.followup_pipeline import FollowupPipeline

def test_pipeline():
    db = SessionLocal()
    try:
        # We need a session_id that might already have some history.
        # Let's insert some mock history using the models directly
        from src.db_service.models import ChatSession, UserQuery, QueryResponse, ChatMessage
        import uuid
        
        test_session_id = f"test-history-{uuid.uuid4().hex[:8]}"
        user_id = "admin@fintax.com"
        
        print("1. Creating test session:", test_session_id)
        session = ChatSession(session_id=test_session_id, user_id=user_id)
        db.add(session)
        db.commit()
        
        print("2. Inserting first interaction: What is GST?")
        q1 = UserQuery(session_id=test_session_id, query_text="What is GST?")
        db.add(q1)
        db.commit()
        
        r1 = QueryResponse(query_id=q1.id, response_text="GST is a Goods and Services Tax introduced in India.")
        db.add(r1)
        db.commit()
        
        m1 = ChatMessage(session_id=test_session_id, query_id=q1.id, response_id=r1.id)
        db.add(m1)
        db.commit()
        
        print("3. Testing followup pipeline with 'Who introduced it?'")
        rewritten, is_followup = FollowupPipeline.process(db, test_session_id, "Who introduced it?")
        
        print(f"\nResults:")
        print(f"Original: Who introduced it?")
        print(f"Is followup?: {is_followup}")
        print(f"Rewritten: {rewritten}")
        
    finally:
        db.close()

if __name__ == "__main__":
    test_pipeline()
