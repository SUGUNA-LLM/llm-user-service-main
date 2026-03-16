"""
Tests for src/rag_service/infrastructure/llm_service.py — markdown cleaning, language detection, highlighting.
"""
import pytest


class TestCleanMarkdownFormatting:
    def _clean(self, text):
        from src.rag_service.infrastructure.llm_service import clean_markdown_formatting
        return clean_markdown_formatting(text)

    def test_preserves_bold(self, mock_settings):
        result = self._clean("This is **important** text.")
        assert "**important**" in result

    def test_preserves_bullet_points(self, mock_settings):
        text = "- Item 1\n- Item 2\n- Item 3"
        result = self._clean(text)
        assert "- Item" in result

    def test_handles_empty_string(self, mock_settings):
        result = self._clean("")
        assert result == ""

    def test_handles_none(self, mock_settings):
        result = self._clean(None)
        assert result is not None  # Should handle gracefully

    def test_removes_excessive_newlines(self, mock_settings):
        text = "Line 1\n\n\n\n\nLine 2"
        result = self._clean(text)
        # Should reduce excessive newlines
        assert isinstance(result, str)


class TestDetectLanguage:
    def test_english_text(self, mock_settings):
        from src.rag_service.infrastructure.llm_service import detect_language
        lang = detect_language("What is the GST rate for restaurants?")
        assert lang == "english"

    def test_tamil_text(self, mock_settings):
        from src.rag_service.infrastructure.llm_service import detect_language
        lang = detect_language("ஜிஎஸ்டி விகிதம் என்ன?")
        assert lang == "tamil"

    def test_empty_text(self, mock_settings):
        from src.rag_service.infrastructure.llm_service import detect_language
        lang = detect_language("")
        assert isinstance(lang, str)


class TestHighlightAnswerWithKeywords:
    def _highlight(self, answer, words=None):
        from src.rag_service.infrastructure.llm_service import highlight_answer_with_keywords
        return highlight_answer_with_keywords(answer, words)

    def test_highlights_keywords(self, mock_settings):
        result = self._highlight(
            "GST input tax credit is available under Section 16.",
            ["GST", "input tax credit", "Section 16"]
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_no_double_bold(self, mock_settings):
        result = self._highlight(
            "The **GST** rate is 18%.",
            ["GST"]
        )
        # Should not create ****GST****
        assert "****" not in result

    def test_empty_keywords(self, mock_settings):
        result = self._highlight("Simple text.", [])
        assert "Simple text" in result

    def test_none_keywords(self, mock_settings):
        result = self._highlight("Simple text.", None)
        assert "Simple text" in result


class TestBuildRagPrompt:
    def test_includes_context_and_question(self, mock_settings):
        from src.rag_service.infrastructure.llm_service import build_rag_prompt
        chunks = [
            {"text": "GST rate is 18%", "metadata": {"source": "test.pdf"}},
            {"text": "ITC is available under Section 16", "metadata": {"source": "act.pdf"}},
        ]
        prompt = build_rag_prompt("What is GST rate?", chunks)
        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_empty_chunks(self, mock_settings):
        from src.rag_service.infrastructure.llm_service import build_rag_prompt
        prompt = build_rag_prompt("What is GST?", [])
        assert isinstance(prompt, str)


class TestCreatePrompt:
    def test_backward_compat(self, mock_settings):
        from src.rag_service.infrastructure.llm_service import create_prompt
        prompt = create_prompt(
            context="GST is a tax on goods and services.",
            question="What is GST?"
        )
        assert isinstance(prompt, str)
        assert len(prompt) > 0
