from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime


# =============================================================================
# QUERY / RESPONSE (existing + Phase 2 updates)
# =============================================================================

class QueryRequest(BaseModel):
    question: str
    expansion_strategy: Optional[str] = None


class QueryCreate(BaseModel):
    query_text: Optional[str] = None
    question: Optional[str] = None  # Alias for query_text
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    is_temporary: Optional[bool] = False
    language: Optional[str] = None
    query_metadata: Optional[dict] = None

    def get_question_text(self) -> str:
        """Get question text (supports both 'question' and 'query_text' fields)."""
        return self.question or self.query_text or ""


class QueryOut(BaseModel):
    id: int
    query_text: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    is_temporary: Optional[bool] = False
    language: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class ResponseCreate(BaseModel):
    query_id: int
    response_text: str
    retrieved_context_ids: Optional[List[int]] = None
    llm_model: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    latency_ms: Optional[int] = None
    response_metadata: Optional[dict] = None
    tags: Optional[List[str]] = None
    language_response: Optional[Dict[str, str]] = None  # e.g. {"english": "...", "tamil": "..."}


class ResponseOut(BaseModel):
    id: int
    query_id: Optional[int] = None
    response_text: str
    tags: Optional[List[str]] = None
    language_response: Optional[Dict[str, str]] = None
    created_at: datetime

    class Config:
        from_attributes = True


# =============================================================================
# LEGACY SESSION (existing - sessions table)
# =============================================================================

class SessionIn(BaseModel):
    session_id: str


class SessionOut(BaseModel):
    session_id: str
    created_at: str
    last_activity_at: str
    query_count: int


# =============================================================================
# PHASE 2: ChatSession
# =============================================================================

class ChatSessionCreate(BaseModel):
    user_id: str
    session_id: Optional[str] = None  # If not provided, API can generate UUID
    is_temporary: bool = False


class ChatSessionOut(BaseModel):
    id: int
    user_id: str
    session_id: str
    is_temporary: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ChatSessionUpdate(BaseModel):
    is_temporary: Optional[bool] = None


class ChatSessionUpdateWithId(BaseModel):
    """For PATCH /api/sessions (session_id in body)."""
    session_id: str
    is_temporary: Optional[bool] = None


class SessionHistoryTitleUpdate(BaseModel):
    """Body for PATCH /sessions/{session_id}/history - rename chat title in sidebar."""
    title: str = Field(..., min_length=1, max_length=200)


# =============================================================================
# PHASE 2: ChatMessage
# =============================================================================

class ChatMessageCreate(BaseModel):
    session_id: str
    query_id: int
    response_id: int
    react: bool = False
    tags: Optional[List[str]] = None
    feedback: Optional[str] = Field(None, pattern="^(up|down)$")


class ChatMessageOut(BaseModel):
    id: int
    session_id: str
    query_id: int
    response_id: int
    react: bool
    tags: Optional[List[str]] = None
    feedback: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class ChatMessageUpdate(BaseModel):
    react: Optional[bool] = None
    tags: Optional[List[str]] = None
    feedback: Optional[str] = Field(None, pattern="^(up|down)$")


# =============================================================================
# PHASE 2: Subscription
# =============================================================================

class SubscriptionCreate(BaseModel):
    user_id: str
    plan_type: str = "Free"  # Free, Pro, Enterprise
    features: Optional[Dict[str, Any]] = None
    usage_limits: Optional[Dict[str, Any]] = None
    expires_at: Optional[datetime] = None


class SubscriptionOut(BaseModel):
    id: int
    user_id: str
    plan_type: str
    features: Optional[Dict[str, Any]] = None
    usage_limits: Optional[Dict[str, Any]] = None
    created_at: datetime
    expires_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class SubscriptionUpdate(BaseModel):
    plan_type: Optional[str] = None
    features: Optional[Dict[str, Any]] = None
    usage_limits: Optional[Dict[str, Any]] = None
    expires_at: Optional[datetime] = None


# =============================================================================
# PHASE 2: FileUpload
# =============================================================================

class FileUploadCreate(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    file_path: str
    file_type: Optional[str] = None
    folder_assignment: Optional[str] = None  # GST, IT, ETC
    tags: Optional[List[str]] = None


class FileUploadOut(BaseModel):
    id: int
    user_id: str
    session_id: Optional[str] = None
    file_path: str
    file_type: Optional[str] = None
    folder_assignment: Optional[str] = None
    tags: Optional[List[str]] = None
    uploaded_at: datetime

    class Config:
        from_attributes = True


class FileUploadUpdate(BaseModel):
    folder_assignment: Optional[str] = None
    tags: Optional[List[str]] = None


# =============================================================================
# PHASE 2: MessageReaction (Emoji Reactions)
# =============================================================================

class ReactionCreate(BaseModel):
    """Schema for creating or updating a reaction."""
    message_id: int
    user_id: str
    reaction: str = Field(..., description="Emoji string (e.g., '👍', '❤️', '😂')")


class ReactionOut(BaseModel):
    """Schema for reaction output."""
    id: int
    message_id: int
    user_id: str
    reaction: str
    created_at: datetime

    class Config:
        from_attributes = True


class ReactionSummary(BaseModel):
    """Schema for reaction summary grouped by emoji."""
    reaction: str  # Emoji string
    count: int  # Number of users who reacted with this emoji


class MessageReactionsResponse(BaseModel):
    """Schema for GET /react/{message_id} response."""
    message_id: int
    reactions: List[ReactionSummary]  # List of reactions with counts
    total_reactions: int  # Total number of reactions
