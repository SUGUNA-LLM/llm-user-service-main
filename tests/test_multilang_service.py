"""
Tests for src/rag_service/application/multilang_service.py — bilingual response building.
"""
import pytest
from unittest.mock import patch, MagicMock


class TestBuildLanguageResponse:
    def test_english_only_no_tamil_hint(self, mock_settings):
        from src.rag_service.application.multilang_service import build_language_response
        result = build_language_response("GST rate is 18%", language_hint=None, include_tamil=True)
        assert "english" in result
        assert result["english"] == "GST rate is 18%"

    def test_tamil_hint_triggers_translation(self, mock_settings):
        with patch("src.rag_service.application.multilang_service.get_bilingual_response") as mock_bi:
            mock_bi.return_value = {"english": "GST rate is 18%", "tamil": "ஜிஎஸ்டி விகிதம் 18%"}
            from src.rag_service.application.multilang_service import build_language_response
            result = build_language_response("GST rate is 18%", language_hint="tamil", include_tamil=True)
            assert result["english"] == "GST rate is 18%"

    def test_no_include_tamil(self, mock_settings):
        from src.rag_service.application.multilang_service import build_language_response
        result = build_language_response("Test answer", language_hint="tamil", include_tamil=False)
        assert "english" in result


class TestGetBilingualResponse:
    def test_english_only_when_no_tamil_requested(self, mock_settings):
        from src.rag_service.application.multilang_service import get_bilingual_response
        result = get_bilingual_response("Hello world", request_tamil=False)
        assert result["english"] == "Hello world"
        assert result["tamil"] == ""

    def test_empty_input(self, mock_settings):
        from src.rag_service.application.multilang_service import get_bilingual_response
        result = get_bilingual_response("", request_tamil=False)
        assert result["english"] == ""

    @patch("src.rag_service.infrastructure.mistral.call_mistral_chat")
    def test_tamil_translation_via_llm(self, mock_llm, mock_settings):
        mock_settings.MISTRAL_API_KEY = "test-key"
        mock_llm.return_value = {"content": "ஜிஎஸ்டி விகிதம் 18%"}
        from src.rag_service.application.multilang_service import get_bilingual_response
        result = get_bilingual_response("GST rate is 18%", request_tamil=True)
        assert result["english"] == "GST rate is 18%"
        assert result["tamil"] == "ஜிஎஸ்டி விகிதம் 18%"

    def test_no_api_key_skips_tamil(self, mock_settings):
        mock_settings.MISTRAL_API_KEY = ""
        from src.rag_service.application.multilang_service import get_bilingual_response
        result = get_bilingual_response("Test", request_tamil=True)
        assert result["english"] == "Test"
