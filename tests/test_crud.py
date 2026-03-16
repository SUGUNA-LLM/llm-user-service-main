"""
Tests for src/db_service/crud.py — CRUD operations with mocked DB.
"""
import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime


class TestCreateQuery:
    def test_creates_and_commits(self, mock_settings, mock_db):
        from src.db_service.crud import create_query
        from src.shared.schemas import QueryCreate

        query_data = QueryCreate(
            query_text="What is GST?",
            user_id="test@fintax.com",
            session_id="session-123",
            is_temporary=False,
            language="en",
        )

        mock_query = MagicMock()
        mock_query.id = 1
        mock_query.query_text = "What is GST?"
        mock_query.session_id = "session-123"
        mock_query.created_at = datetime.utcnow()

        mock_db.refresh = MagicMock(side_effect=lambda x: setattr(x, 'id', 1))

        result = create_query(mock_db, query_data)
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called()


class TestSafeContextIds:
    def test_coerces_to_int_list(self, mock_settings):
        from src.db_service.crud import _safe_context_ids
        result = _safe_context_ids([1, "2", 3.0, None])
        assert isinstance(result, list)
        # Should filter Nones and coerce
        for item in result:
            if item is not None:
                assert isinstance(item, int)

    def test_none_input(self, mock_settings):
        from src.db_service.crud import _safe_context_ids
        result = _safe_context_ids(None)
        assert result is None or result == []

    def test_empty_list(self, mock_settings):
        from src.db_service.crud import _safe_context_ids
        result = _safe_context_ids([])
        assert result == [] or result is None


class TestNormalizeReact:
    def test_emoji_passes_through(self, mock_settings):
        from src.db_service.crud import _normalize_react
        assert _normalize_react("👍") == "👍"

    def test_empty_becomes_no_react(self, mock_settings):
        from src.db_service.crud import _normalize_react
        assert _normalize_react("") == "no_react"

    def test_none_becomes_no_react(self, mock_settings):
        from src.db_service.crud import _normalize_react
        assert _normalize_react(None) == "no_react"

    def test_bool_true_becomes_no_react(self, mock_settings):
        from src.db_service.crud import _normalize_react
        assert _normalize_react("true") == "no_react"

    def test_bool_false_becomes_no_react(self, mock_settings):
        from src.db_service.crud import _normalize_react
        assert _normalize_react("false") == "no_react"


class TestSchemas:
    """Test Pydantic schema validation."""

    def test_query_create_get_question_text(self, mock_settings):
        from src.shared.schemas import QueryCreate
        q = QueryCreate(query_text="What is GST?")
        assert q.get_question_text() == "What is GST?"

    def test_query_create_question_alias(self, mock_settings):
        from src.shared.schemas import QueryCreate
        q = QueryCreate(question="What is TDS?")
        assert q.get_question_text() == "What is TDS?"

    def test_query_create_prefers_question(self, mock_settings):
        from src.shared.schemas import QueryCreate
        q = QueryCreate(question="Question", query_text="Query Text")
        assert q.get_question_text() == "Question"

    def test_response_create_valid(self, mock_settings):
        from src.shared.schemas import ResponseCreate
        r = ResponseCreate(
            query_id=1,
            response_text="GST rate is 18%",
            tags=["GST"],
            language_response={"english": "GST rate is 18%", "tamil": ""},
        )
        assert r.query_id == 1
        assert r.tags == ["GST"]

    def test_chat_message_create_defaults(self, mock_settings):
        from src.shared.schemas import ChatMessageCreate
        m = ChatMessageCreate(session_id="s1", query_id=1, response_id=1)
        assert m.react == "no_react"

    def test_chat_message_out_normalizes_react(self, mock_settings):
        from src.shared.schemas import ChatMessageOut
        m = ChatMessageOut(
            id=1, session_id="s1", query_id=1, response_id=1,
            react="true", created_at=datetime.utcnow()
        )
        assert m.react == "no_react"

    def test_session_history_title_update(self, mock_settings):
        from src.shared.schemas import SessionHistoryTitleUpdate
        update = SessionHistoryTitleUpdate(title="New Chat Title")
        assert update.title == "New Chat Title"
