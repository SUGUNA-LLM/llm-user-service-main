from app.database import SessionLocal, engine, Base
from app import models
import uuid
from datetime import datetime

# Import all models to ensure they're registered with Base
from app.models import (
    ChatSession, ChatMessage, Subscription, FileUpload,
    UserQuery, QueryResponse, DocumentChunk, Session
)

# Create all tables first
print("Creating database tables...")
try:
    Base.metadata.create_all(bind=engine, checkfirst=True)
    
    # Add missing columns to existing tables if needed
    from sqlalchemy import text, inspect
    inspector = inspect(engine)
    
    # Check and add is_temporary to user_queries if missing
    try:
        if 'user_queries' in inspector.get_table_names():
            columns = [col['name'] for col in inspector.get_columns('user_queries')]
            if 'is_temporary' not in columns:
                print("Adding is_temporary column to user_queries table...")
                with engine.begin() as conn:
                    conn.execute(text("ALTER TABLE user_queries ADD COLUMN is_temporary BOOLEAN NOT NULL DEFAULT FALSE"))
                print("Column added successfully")
    except Exception as e:
        if 'duplicate column' not in str(e).lower() and 'already exists' not in str(e).lower():
            print(f"Warning adding is_temporary column: {e}")
    
    # Check and add tags and language_response to query_responses if missing
    try:
        if 'query_responses' in inspector.get_table_names():
            columns = [col['name'] for col in inspector.get_columns('query_responses')]
            if 'tags' not in columns:
                print("Adding tags column to query_responses table...")
                with engine.begin() as conn:
                    conn.execute(text("ALTER TABLE query_responses ADD COLUMN tags JSON"))
                print("Column added successfully")
            if 'language_response' not in columns:
                print("Adding language_response column to query_responses table...")
                with engine.begin() as conn:
                    conn.execute(text("ALTER TABLE query_responses ADD COLUMN language_response JSON"))
                print("Column added successfully")
    except Exception as e:
        if 'duplicate column' not in str(e).lower() and 'already exists' not in str(e).lower():
            print(f"Warning adding query_responses columns: {e}")

    # Check and add is_deleted to chat_sessions if missing (SoftDeleteMixin)
    try:
        if 'chat_sessions' in inspector.get_table_names():
            columns = [col['name'] for col in inspector.get_columns('chat_sessions')]
            if 'is_deleted' not in columns:
                print("Adding is_deleted column to chat_sessions table...")
                with engine.begin() as conn:
                    conn.execute(text("ALTER TABLE chat_sessions ADD COLUMN is_deleted BOOLEAN NOT NULL DEFAULT FALSE"))
                    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_chat_sessions_is_deleted ON chat_sessions (is_deleted)"))
                print("Column added successfully")
    except Exception as e:
        if 'duplicate column' not in str(e).lower() and 'already exists' not in str(e).lower():
            print(f"Warning adding is_deleted column: {e}")

    print("Tables created/verified successfully\n")
except Exception as e:
    print(f"Warning during table creation: {e}")
    import traceback
    traceback.print_exc()
    print("Continuing with test...\n")

db = SessionLocal()

try:
    # Generate unique test values
    test_user_id = f"test_user_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    test_session_id = f"test_session_{uuid.uuid4().hex[:8]}"
    
    # Test ChatSession creation
    session = models.ChatSession(
        user_id=test_user_id,
        session_id=test_session_id,
        is_temporary=False
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    print(f"ChatSession created: ID={session.id}, session_id={session.session_id}")
    
    # Test UserQuery creation
    query = models.UserQuery(
        user_id=test_user_id,
        session_id=test_session_id,
        query_text="What is GST?",
        is_temporary=False
    )
    db.add(query)
    db.commit()
    db.refresh(query)
    print(f"UserQuery created: ID={query.id}, query_text={query.query_text}")
    
    # Test QueryResponse creation
    response = models.QueryResponse(
        query_id=query.id,
        response_text="GST stands for Goods and Services Tax",
        tags=["tax", "gst"],
        language_response={
            "english": "GST stands for Goods and Services Tax",
            "tamil": "GST என்பது பொருட்கள் மற்றும் சேவை வரியைக் குறிக்கிறது"
        }
    )
    db.add(response)
    db.commit()
    db.refresh(response)
    print(f"QueryResponse created: ID={response.id}, tags={response.tags}")
    
    # Test ChatMessage creation
    message = models.ChatMessage(
        session_id=test_session_id,
        query_id=query.id,
        response_id=response.id,
        is_favourite=False,
        tags=["gst"],
        feedback="up"
    )
    db.add(message)
    db.commit()
    print(f"ChatMessage created: ID={message.id}")
    
    # Test Subscription creation
    subscription = models.Subscription(
        user_id=test_user_id,
        plan_type="Pro",
        features={"ai_chat": True, "file_upload": True},
        usage_limits={"queries_per_month": 5000}
    )
    db.add(subscription)
    db.commit()
    print(f"Subscription created: ID={subscription.id}, plan={subscription.plan_type}")
    
    # Test FileUpload creation
    file_upload = models.FileUpload(
        user_id=test_user_id,
        session_id=test_session_id,
        file_path="uploads/test.pdf",
        file_type="application/pdf",
        folder_assignment="GST",
        tags=["invoice", "2024"]
    )
    db.add(file_upload)
    db.commit()
    print(f"FileUpload created: ID={file_upload.id}, file_path={file_upload.file_path}")
    
    print("\nAll models working correctly!")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
    db.rollback()
finally:
    db.close()
