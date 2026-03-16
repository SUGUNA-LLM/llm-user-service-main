"""
Tests for src/auth_service/application/session_service.py — session management.
"""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
from datetime import datetime


class TestCreateNewSession:
    def test_creates_session_with_user_id(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import create_new_session
        mock_db.refresh = MagicMock()

        result = create_new_session(mock_db, "user@test.com")
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()

    def test_session_id_format(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import create_new_session

        # Mock refresh to set attributes
        def fake_refresh(obj):
            obj.session_id = obj.session_id  # Keep the generated ID

        mock_db.refresh = fake_refresh
        session = create_new_session(mock_db, "user@test.com")
        assert isinstance(session.session_id, str)
        assert "-" in session.session_id  # Format: DDMMYYYY-hex8


class TestGetSessionForUser:
    def test_found_returns_session(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import get_session_for_user

        mock_session = MagicMock()
        mock_session.session_id = "123"
        mock_session.user_id = "user@test.com"
        mock_db.query.return_value.filter.return_value.first.return_value = mock_session

        result = get_session_for_user(mock_db, "123", "user@test.com")
        assert result is mock_session

    def test_wrong_user_returns_none(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import get_session_for_user

        mock_db.query.return_value.filter.return_value.first.return_value = None
        result = get_session_for_user(mock_db, "123", "wrong@test.com")
        assert result is None


class TestGetOrCreateSession:
    def test_existing_session_returns_not_created(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import get_or_create_session

        mock_session = MagicMock()
        mock_session.session_id = "existing-session"
        mock_session.user_id = "user@test.com"
        mock_db.query.return_value.filter.return_value.first.return_value = mock_session

        session, created = get_or_create_session(mock_db, "user@test.com", "existing-session")
        assert created is False
        assert session is mock_session

    def test_new_session_created(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import get_or_create_session

        mock_db.query.return_value.filter.return_value.first.return_value = None
        mock_db.refresh = MagicMock()

        session, created = get_or_create_session(mock_db, "user@test.com", None)
        assert created is True
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()


class TestTrackSession:
    def test_increments_query_count(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import track_session

        mock_session = MagicMock()
        mock_session.query_count = 5
        mock_db.query.return_value.filter.return_value.first.return_value = mock_session

        result = track_session(mock_db, "session-123")
        # Should update query_count to 6
        assert mock_session.query_count == 6

    def test_creates_new_session_if_not_found(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import track_session

        mock_db.query.return_value.filter.return_value.first.return_value = None
        mock_db.refresh = MagicMock()

        result = track_session(mock_db, "new-session")
        mock_db.add.assert_called_once()

    def test_empty_session_id_returns_none(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import track_session
        result = track_session(mock_db, "")
        assert result is None


class TestCloseSession:
    def test_deletes_existing_session(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import close_session

        mock_session = MagicMock()
        mock_db.query.return_value.filter.return_value.first.return_value = mock_session

        result = close_session(mock_db, "session-123")
        assert result is True
        mock_db.delete.assert_called_once_with(mock_session)

    def test_returns_false_for_missing_session(self, mock_settings, mock_db):
        from src.auth_service.application.session_service import close_session

        mock_db.query.return_value.filter.return_value.first.return_value = None
        result = close_session(mock_db, "nonexistent")
        assert result is False
