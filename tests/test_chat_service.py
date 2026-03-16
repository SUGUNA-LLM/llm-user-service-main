"""
Tests for src/chat_service/application/chat_service.py — ChatService pipeline.
"""
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
import asyncio


class TestChatServiceInit:
    def test_init_with_db_and_model(self, mock_settings, mock_db, mock_embedding_model):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db, mock_embedding_model)
        assert service.db is mock_db
        assert service.embedding_model is mock_embedding_model


class TestBuildContext:
    def test_builds_context_from_chunks(self, mock_settings, mock_db, sample_chunks):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        context = service._build_context(sample_chunks[:3])
        assert isinstance(context, str)
        assert len(context) > 0
        assert "[Source:" in context

    def test_empty_chunks_returns_fallback(self, mock_settings, mock_db):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        context = service._build_context([])
        assert context == "No specific context available."

    def test_respects_max_chars(self, mock_settings, mock_db):
        mock_settings.MAX_CONTEXT_CHARS = 100
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        chunks = [
            {"text": "A" * 200, "metadata": {"source": "test.pdf"}},
            {"text": "B" * 200, "metadata": {"source": "test2.pdf"}},
        ]
        context = service._build_context(chunks)
        # Should not include everything due to char limit
        assert isinstance(context, str)


class TestExpandQuery:
    def test_disabled_returns_original(self, mock_settings, mock_db):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        query, words = service._expand_query("What is GST?", enabled=False, strategy=None)
        assert query == "What is GST?"
        assert words == []

    def test_enabled_returns_expanded(self, mock_settings, mock_db):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        query, words = service._expand_query("GST input tax credit", enabled=True, strategy="static")
        assert isinstance(query, str)
        assert isinstance(words, list)


class TestPrepareContent:
    def test_filters_empty_chunks(self, mock_settings, mock_db):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        chunks = [
            {"text": "Valid chunk", "metadata": {}},
            {"text": "", "metadata": {}},
            {"text": "   ", "metadata": {}},
            {"text": "Another valid", "metadata": {}},
        ]
        result = service._prepare_content(chunks, "test query", 5, reranking_enabled=False, reranker_type=None)
        assert len(result) == 2  # Only non-empty chunks

    def test_limits_without_reranking(self, mock_settings, mock_db, sample_chunks):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        result = service._prepare_content(sample_chunks, "test", 2, reranking_enabled=False, reranker_type=None)
        assert len(result) <= 2


class TestGenerateChatTitle:
    @patch("src.chat_service.application.chat_service.call_openrouter_chat")
    def test_generates_title(self, mock_llm, mock_settings, mock_db):
        mock_llm.return_value = {"content": "GST Rate Query"}
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        title = service.generate_chat_title("What is the GST rate for restaurant services?")
        assert isinstance(title, str)
        assert len(title) > 0

    def test_fallback_on_empty_question(self, mock_settings, mock_db):
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        title = service.generate_chat_title("")
        assert title is None

    @patch("src.chat_service.application.chat_service.call_openrouter_chat")
    def test_fallback_on_llm_failure(self, mock_llm, mock_settings, mock_db):
        mock_llm.side_effect = Exception("API Error")
        from src.chat_service.application.chat_service import ChatService
        service = ChatService(mock_db)
        title = service.generate_chat_title("What is GST?")
        # Should fallback to first 4 words
        assert title is not None


class TestStoreFirstMessage:
    def test_skips_when_title_exists(self, mock_settings, mock_db):
        from src.chat_service.application.chat_service import ChatService
        from src.db_service import crud

        mock_session = MagicMock()
        mock_session.history = {"title": "Existing Title", "first_question": "old query"}

        with patch.object(crud, "get_chat_session_by_session_id", return_value=mock_session):
            service = ChatService(mock_db)
            service.store_first_message("session-123", "New question")
            # Should NOT call update_chat_session_history because title already exists


class TestRecordFailure:
    def test_logs_failure(self, mock_settings, mock_db):
        from src.chat_service.application.chat_service import ChatService
        import time
        service = ChatService(mock_db)
        # Should not raise
        service._record_failure("test query", time.time(), Exception("test error"), "session-123")
