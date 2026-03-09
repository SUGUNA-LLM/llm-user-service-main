import asyncio
import uuid
from src.db_service.database import SessionLocal
from src.chat_service.application.chat_service import ChatService
from src.shared.schemas import QueryCreate

def test_chat_service():
    db = SessionLocal()
    try:
        from src.db_service.models import ChatSession
        
        # 1. Create a mock session directly
        test_session_id = f"test-chat-{uuid.uuid4().hex[:8]}"
        user_email = "test.user@example.com"
        
        session = ChatSession(session_id=test_session_id, user_id=user_email)
        db.add(session)
        db.commit()
        
        print(f"Created session: {test_session_id} for {user_email}\n")
        
        chat_service = ChatService(db)
        
        # 2. Ask Base Question
        req1 = QueryCreate(query_text="What is GST?", session_id=test_session_id, user_id=user_email)
        print("User: What is GST?")
        res1 = asyncio.run(chat_service.process_chat(req1, user_email))
        print(f"Assistant: {res1['answer'][:200]}...\n")
        
        # 3. Ask Followup Question
        req2 = QueryCreate(query_text="Who introduced it?", session_id=test_session_id, user_id=user_email)
        print("User: Who introduced it?")
        res2 = asyncio.run(chat_service.process_chat(req2, user_email))
        print(f"Assistant: {res2['answer'][:200]}...\n")
        
    finally:
        db.close()

if __name__ == "__main__":
    test_chat_service()

