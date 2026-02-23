from sqlalchemy import Column, Integer, String, Text, TIMESTAMP, JSON, ARRAY, Boolean, DateTime, Enum, ForeignKey, UniqueConstraint
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from .database import Base
import enum

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(Vector(384))
    source_name = Column(String(500))
    file_path = Column(String(1000))
    page_number = Column(Integer)
    chunk_index = Column(Integer)
    section = Column(String(200))
    file_type = Column(String(50))
    folder_assignment = Column(String(50), nullable=True, index=True)  # GST, IT, ETC - Phase 2
    ingested_at = Column(TIMESTAMP, server_default=func.now())
    chunk_metadata = Column(JSON, name="metadata")  # may include "tags" array


# ============================================================================
# ENUM CLASSES FOR CONSTRAINED VALUES
# ============================================================================

class PlanTypeEnum(str, enum.Enum):
    """Enumeration for subscription plan types."""
    FREE = "Free"
    PRO = "Pro"
    ENTERPRISE = "Enterprise"


class FolderAssignmentEnum(str, enum.Enum):
    """Enumeration for folder assignment types."""
    GST = "GST"
    IT = "IT"
    ETC = "ETC"


# ============================================================================
# SOFT DELETE MIXIN
# ============================================================================

class SoftDeleteMixin:
    """Mixin adding soft-delete flag; filter with is_deleted==False to exclude deleted rows."""
    is_deleted = Column(Boolean, default=False, index=True)


# ============================================================================
# PHASE 1: NEW MODELS - Foundation & Database Schema Updates
# ============================================================================

class ChatSession(Base, SoftDeleteMixin):
    """
    Chat session. history JSON stores: {"title": "Short generated title", "first_question": "User first message"}.
    """
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(100), nullable=False, index=True)  # Foreign key to user
    session_id = Column(String(100), unique=True, nullable=False, index=True)  # Unique session identifier
    is_temporary = Column(Boolean, default=False, nullable=False)  # Flag for temporary sessions
    created_at = Column(TIMESTAMP, server_default=func.now(), nullable=False)  # Auto-set on creation
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), nullable=False)  # Auto-update on modification
    # ChatGPT-style sidebar: title and first question stored here (no new tables)
    history = Column(JSON, nullable=True)  # PostgreSQL: JSONB via migration. Structure: {"title": "...", "first_question": "..."}. Default '{}' in DB.


class ChatMessage(Base):
    
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), ForeignKey("chat_sessions.session_id"), nullable=False, index=True)  # Foreign key to ChatSession
    query_id = Column(Integer, ForeignKey("user_queries.id"), nullable=False, index=True)  # Foreign key to UserQuery
    response_id = Column(Integer, ForeignKey("query_responses.id"), nullable=False, index=True)  # Foreign key to QueryResponse
    react = Column(Boolean, default=False, nullable=False, index=True)  # User favorite flag
    tags = Column(JSON, nullable=True, index=True)  # JSON array of tags (e.g., ["important", "tax"])
    feedback = Column(String(10), nullable=True)  # 'up', 'down', or null for user feedback
    created_at = Column(TIMESTAMP, server_default=func.now(), nullable=False)  # Auto-set on creation


class MessageReaction(Base):
    """
    Facebook-style emoji reactions for chat messages.
    Allows users to react to messages with emojis (👍, ❤️, 😂, etc.).
    One reaction per user per message (enforced by unique constraint).
    """
    __tablename__ = "message_reactions"

    id = Column(Integer, primary_key=True, index=True)
    message_id = Column(Integer, ForeignKey("chat_messages.id"), nullable=False, index=True)  # Foreign key to ChatMessage
    user_id = Column(String(100), nullable=False, index=True)  # User who reacted
    reaction = Column(String(10), nullable=False)  # Emoji string (e.g., "👍", "❤️", "😂")
    created_at = Column(TIMESTAMP, server_default=func.now(), nullable=False)  # Auto-set on creation

    # Unique constraint: one reaction per user per message
    __table_args__ = (
        UniqueConstraint('user_id', 'message_id', name='uq_user_message_reaction'),
    )


class Subscription(Base):
    
    __tablename__ = "subscriptions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(100), nullable=False, index=True)  # Foreign key to user
    plan_type = Column(String(20), nullable=False, default="Free")  # Plan type: Free, Pro, Enterprise
    features = Column(JSON, nullable=True)  # JSON object for plan features
    usage_limits = Column(JSON, nullable=True)  # JSON object for usage limits
    created_at = Column(TIMESTAMP, server_default=func.now(), nullable=False)  # Auto-set on creation
    expires_at = Column(TIMESTAMP, nullable=True)  # Expiration date (null for lifetime plans)


class FileUpload(Base):
    
    __tablename__ = "file_uploads"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String(100), nullable=False, index=True)  # Foreign key to user
    session_id = Column(String(100), ForeignKey("chat_sessions.session_id"), nullable=True, index=True)  # Foreign key to ChatSession (optional)
    file_path = Column(String(1000), nullable=False)  # Path to uploaded file
    file_type = Column(String(50), nullable=True)  # File type (PDF, CSV, TXT, etc.)
    folder_assignment = Column(String(50), nullable=True)  # Folder organization: GST, IT, ETC
    tags = Column(JSON, nullable=True)  # JSON array of tags
    uploaded_at = Column(TIMESTAMP, server_default=func.now(), nullable=False)  # Auto-set on creation


# ============================================================================
# PHASE 1: UPDATED EXISTING MODELS
# ============================================================================

class UserQuery(Base):
    
    __tablename__ = "user_queries"

    id = Column(Integer, primary_key=True, index=True)
    query_text = Column(Text, nullable=False)
    user_id = Column(String(100), nullable=True)
    session_id = Column(String(100), ForeignKey("chat_sessions.session_id"), nullable=True, index=True)  # Foreign key to ChatSession
    is_temporary = Column(Boolean, default=False, nullable=False)  # NEW: Flag for temporary queries
    created_at = Column(TIMESTAMP, server_default=func.now(), nullable=False)
    language = Column(String(10), nullable=True)
    query_metadata = Column(JSON, nullable=True)


class QueryResponse(Base):
    
    __tablename__ = "query_responses"

    id = Column(Integer, primary_key=True, index=True)
    query_id = Column(Integer, ForeignKey("user_queries.id"), nullable=True)
    response_text = Column(Text, nullable=False)
    retrieved_context_ids = Column(ARRAY(Integer), nullable=True)
    llm_model = Column(String(100), nullable=True)
    latency_ms = Column(Integer, nullable=True)
    tags = Column(JSON, nullable=True)  # JSON array of tags
    language_response = Column(JSON, nullable=True)  # {"english": "", "tamil": ""}
    created_at = Column(TIMESTAMP, server_default=func.now(), nullable=False)
    response_metadata = Column(JSON, nullable=True)


class Session(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), unique=True, nullable=False, index=True)
    created_at = Column(TIMESTAMP, server_default=func.now())
    last_activity_at = Column(TIMESTAMP, server_default=func.now())
    query_count = Column(Integer, default=0, nullable=False)
