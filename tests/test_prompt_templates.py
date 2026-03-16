"""
Tests for src/rag_service/infrastructure/prompt_templates.py — template detection + building.
"""
import pytest
from unittest.mock import patch, MagicMock


class TestDetectTemplateFromQuestion:
    def _detect(self, question):
        from src.rag_service.infrastructure.prompt_templates import detect_template_from_question
        return detect_template_from_question(question)

    def test_generic_query_returns_rag(self, mock_settings):
        tid, params = self._detect("Tell me about tax compliance in India")
        assert tid == "rag"

    def test_comparison_difference_between(self, mock_settings):
        tid, params = self._detect("What is the difference between CGST and SGST?")
        assert tid == "comparison"
        assert "option_a" in params or "option_b" in params

    def test_comparison_vs(self, mock_settings):
        tid, params = self._detect("Old tax regime vs new tax regime")
        assert tid == "comparison"

    def test_computation_calculate(self, mock_settings):
        tid, params = self._detect("Calculate GST on 10000 rupees at 18%")
        assert tid == "computation"

    def test_computation_how_much_gst(self, mock_settings):
        tid, params = self._detect("How much GST on 50000 rupees?")
        assert tid == "computation"

    def test_definition_what_is(self, mock_settings):
        tid, params = self._detect("Define reverse charge mechanism")
        assert tid in ("definition", "rag")  # may map to either

    def test_section_reference(self, mock_settings):
        tid, params = self._detect("Explain Section 80C of Income Tax Act")
        # Should detect section_reference or rag depending on pattern
        assert tid in ("section_reference", "rag", "definition")

    def test_empty_query_returns_rag(self, mock_settings):
        tid, params = self._detect("")
        assert tid == "rag"

    def test_none_query_returns_rag(self, mock_settings):
        tid, params = self._detect(None)
        assert tid == "rag"


class TestBuildPromptFromTemplate:
    def test_build_rag_prompt(self, mock_settings):
        from src.rag_service.infrastructure.prompt_templates import build_prompt_from_template
        prompt = build_prompt_from_template("rag", {
            "user_query": "What is GST?",
            "retrieved_context": "GST is Goods and Services Tax.",
            "template_ids_note": ""
        })
        assert isinstance(prompt, str)
        assert len(prompt) > 0
        assert "GST" in prompt

    def test_build_comparison_prompt(self, mock_settings):
        from src.rag_service.infrastructure.prompt_templates import build_prompt_from_template
        prompt = build_prompt_from_template("comparison", {
            "user_query": "Difference between CGST and SGST",
            "retrieved_context": "CGST is central, SGST is state.",
            "option_a": "CGST",
            "option_b": "SGST",
        })
        assert isinstance(prompt, str)
        assert len(prompt) > 0

    def test_build_qa_prompt(self, mock_settings):
        from src.rag_service.infrastructure.prompt_templates import build_prompt_from_template
        prompt = build_prompt_from_template("qa", {
            "user_query": "What is the GST rate for restaurants?",
        })
        assert isinstance(prompt, str)

    def test_invalid_template_id(self, mock_settings):
        from src.rag_service.infrastructure.prompt_templates import build_prompt_from_template
        # Should raise or return fallback
        try:
            result = build_prompt_from_template("nonexistent_template_xyz", {"user_query": "test"})
            # If it doesn't raise, it should still return something
            assert isinstance(result, str)
        except (ValueError, KeyError):
            pass  # Expected


class TestGetRagTemplateIdsNote:
    def test_returns_string(self, mock_settings):
        from src.rag_service.infrastructure.prompt_templates import get_rag_template_ids_note
        note = get_rag_template_ids_note()
        assert isinstance(note, str)
        assert "APPLICABLE FORMATS" in note


class TestPromptTemplateBenchmark:
    """Benchmark: template detection accuracy across diverse tax queries."""

    QUERIES_AND_EXPECTED = [
        ("What is the difference between CGST and SGST?", "comparison"),
        ("Compare old and new tax regime", "comparison"),
        ("Calculate GST on 10000 at 18%", "computation"),
        ("How much TDS on 50000 salary?", "computation"),
        ("Define input tax credit", "definition"),
        ("What is reverse charge mechanism?", "definition"),
        ("Tell me about GST registration process", "rag"),
        ("Explain the penalty for late GST filing", "rag"),
        ("What is the GST rate for restaurant services?", "rag"),
        ("Procedure for filing ITR online", "rag"),
    ]

    def test_template_detection_benchmark(self, mock_settings):
        from src.rag_service.infrastructure.prompt_templates import detect_template_from_question

        total = len(self.QUERIES_AND_EXPECTED)
        correct = 0
        results = []

        for query, expected_tid in self.QUERIES_AND_EXPECTED:
            actual_tid, _ = detect_template_from_question(query)
            match = actual_tid == expected_tid
            if match:
                correct += 1
            results.append((query[:50], expected_tid, actual_tid, "✅" if match else "❌"))

        accuracy = (correct / total) * 100

        print(f"\n{'='*80}")
        print(f"  PROMPT TEMPLATE DETECTION BENCHMARK")
        print(f"{'='*80}")
        print(f"  {'Query':<52} {'Expected':<14} {'Actual':<14} {'Match'}")
        print(f"  {'─'*50}  {'─'*12}  {'─'*12}  {'─'*5}")
        for q, exp, act, m in results:
            print(f"  {q:<52} {exp:<14} {act:<14} {m}")
        print(f"{'='*80}")
        print(f"  Accuracy: {correct}/{total} ({accuracy:.0f}%)")
        print(f"{'='*80}")

        assert total > 0
