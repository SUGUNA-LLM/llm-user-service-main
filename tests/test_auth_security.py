"""
Tests for src/shared/security.py — JWT auth, password hashing, user extraction.
"""
import pytest
from datetime import timedelta
from unittest.mock import patch, MagicMock


class TestAccessToken:
    def test_create_access_token_returns_string(self, mock_settings):
        from src.shared.security import create_access_token
        token = create_access_token("user@example.com")
        assert isinstance(token, str)
        assert len(token) > 0

    def test_decode_access_token_valid(self, mock_settings):
        from src.shared.security import create_access_token, decode_access_token
        email = "admin@fintax.com"
        token = create_access_token(email)
        decoded = decode_access_token(token)
        assert decoded == email

    def test_decode_access_token_with_expiry(self, mock_settings):
        from src.shared.security import create_access_token, decode_access_token
        token = create_access_token("user@test.com", expires_delta=timedelta(hours=1))
        decoded = decode_access_token(token)
        assert decoded == "user@test.com"

    def test_decode_access_token_invalid(self, mock_settings):
        from src.shared.security import decode_access_token
        result = decode_access_token("invalid.token.string")
        assert result is None

    def test_decode_access_token_empty(self, mock_settings):
        from src.shared.security import decode_access_token
        result = decode_access_token("")
        assert result is None


class TestPasswordHashing:
    def test_verify_password_correct(self, mock_settings):
        from src.shared.security import get_password_hash, verify_password
        password = "SecurePass123!"
        hashed = get_password_hash(password)
        assert verify_password(password, hashed) is True

    def test_verify_password_incorrect(self, mock_settings):
        from src.shared.security import get_password_hash, verify_password
        hashed = get_password_hash("correct_password")
        assert verify_password("wrong_password", hashed) is False

    def test_hash_is_not_plaintext(self, mock_settings):
        from src.shared.security import get_password_hash
        password = "MyPassword"
        hashed = get_password_hash(password)
        assert hashed != password


class TestGetCurrentUserEmail:
    def test_from_bearer_token(self, mock_settings):
        from src.shared.security import create_access_token, get_current_user_email
        token = create_access_token("bearer@test.com")
        result = get_current_user_email(
            access_token=None,
            authorization=f"Bearer {token}"
        )
        assert result == "bearer@test.com"

    def test_from_cookie(self, mock_settings):
        from src.shared.security import create_access_token, get_current_user_email
        token = create_access_token("cookie@test.com")
        result = get_current_user_email(
            access_token=token,
            authorization=None
        )
        assert result == "cookie@test.com"

    def test_bearer_takes_priority_over_cookie(self, mock_settings):
        from src.shared.security import create_access_token, get_current_user_email
        bearer_token = create_access_token("bearer@test.com")
        cookie_token = create_access_token("cookie@test.com")
        result = get_current_user_email(
            access_token=cookie_token,
            authorization=f"Bearer {bearer_token}"
        )
        assert result == "bearer@test.com"

    def test_unauthenticated_returns_none(self, mock_settings):
        from src.shared.security import get_current_user_email
        result = get_current_user_email(access_token=None, authorization=None)
        assert result is None

    def test_invalid_bearer_falls_to_cookie(self, mock_settings):
        from src.shared.security import create_access_token, get_current_user_email
        cookie_token = create_access_token("cookie@test.com")
        result = get_current_user_email(
            access_token=cookie_token,
            authorization="Bearer invalid.token"
        )
        assert result == "cookie@test.com"
