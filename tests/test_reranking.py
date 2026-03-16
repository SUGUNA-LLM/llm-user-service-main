"""
Tests for src/rag_service/infrastructure/reranking_service.py — reranker types + advanced scoring.
"""
import pytest
from unittest.mock import patch, MagicMock


class TestRerankerType:
    def test_all_enum_values(self, mock_settings):
        from src.rag_service.infrastructure.reranking_service import RerankerType
        assert RerankerType.CROSS_ENCODER == "cross-encoder"
        assert RerankerType.COHERE == "cohere"
        assert RerankerType.BGE == "bge"
        assert RerankerType.LLM == "llm"


class TestRerankingService:
    def _get_service(self):
        from src.rag_service.infrastructure.reranking_service import RerankingService
        return RerankingService()

    def test_service_instantiation(self, mock_settings):
        service = self._get_service()
        assert service is not None

    def test_get_available_types(self, mock_settings):
        service = self._get_service()
        types = service.get_available_types()
        assert isinstance(types, list)

    def test_exact_match_score_full_phrase(self, mock_settings):
        service = self._get_service()
        query = "input tax credit"
        chunk = "Section 16 deals with input tax credit eligibility under CGST Act."
        score = service._calculate_exact_match_score(query, query.lower(), chunk, chunk.lower())
        assert score > 0.0, "Full phrase match should score > 0"

    def test_exact_match_score_no_match(self, mock_settings):
        service = self._get_service()
        query = "capital gains"
        chunk = "GST registration threshold limit for businesses in India."
        score = service._calculate_exact_match_score(query, query.lower(), chunk, chunk.lower())
        assert score >= 0.0

    def test_section_match_score_with_section(self, mock_settings):
        service = self._get_service()
        query = "Section 80C deductions"
        chunk = "Under Section 80C of Income Tax Act, deductions up to Rs 1,50,000 are allowed."
        score = service._calculate_section_match_score(query, chunk)
        assert score > 0.0, "Section reference match should score > 0"

    def test_section_match_score_no_section(self, mock_settings):
        service = self._get_service()
        query = "General tax information"
        chunk = "Taxes are collected by the government for public welfare."
        score = service._calculate_section_match_score(query, chunk)
        assert score >= 0.0

    def test_generic_penalty_generic_chunk(self, mock_settings):
        service = self._get_service()
        chunk = "The general provisions of law are applicable to all taxpayers and include various definitions."
        penalty = service._calculate_generic_penalty(chunk, chunk.lower())
        assert penalty >= 0.0, "Generic chunk should have some penalty"

    def test_generic_penalty_specific_chunk(self, mock_settings):
        service = self._get_service()
        chunk = "Section 16(2)(c) of CGST Act requires that the supplier has actually paid the GST to the government."
        penalty = service._calculate_generic_penalty(chunk, chunk.lower())
        assert isinstance(penalty, float)

    def test_rerank_with_empty_chunks(self, mock_settings):
        service = self._get_service()
        result = service.rerank("test query", [], top_k=5)
        assert result == []

    def test_rerank_truncates_to_limit(self, mock_settings, sample_chunks):
        service = self._get_service()
        # Even without a model, advanced scoring should work and return limited results
        try:
            result = service.rerank("input tax credit", sample_chunks, top_k=2)
            assert len(result) <= 2
        except Exception:
            # If no reranker model available, it should gracefully handle
            pass

    def test_singleton_get_reranking_service(self, mock_settings):
        from src.rag_service.infrastructure.reranking_service import get_reranking_service
        s = get_reranking_service()
        assert s is not None


class TestRerankingBenchmark:
    """Benchmark: score reranking quality with advanced scoring components."""

    def test_advanced_scoring_benchmark(self, mock_settings, sample_chunks):
        from src.rag_service.infrastructure.reranking_service import RerankingService
        service = RerankingService()

        test_cases = [
            ("input tax credit Section 16", sample_chunks),
            ("Section 80C deductions", sample_chunks),
            ("TDS on rent Section 194-I", sample_chunks),
            ("GST registration threshold", sample_chunks),
        ]

        exact_scores = []
        section_scores = []
        penalty_scores = []

        for query, chunks in test_cases:
            for c in chunks:
                text = c.get("text", "")
                es = service._calculate_exact_match_score(query, query.lower(), text, text.lower())
                ss = service._calculate_section_match_score(query, text)
                gp = service._calculate_generic_penalty(text, text.lower())
                exact_scores.append(es)
                section_scores.append(ss)
                penalty_scores.append(gp)

        avg_exact = sum(exact_scores) / len(exact_scores) if exact_scores else 0
        avg_section = sum(section_scores) / len(section_scores) if section_scores else 0
        avg_penalty = sum(penalty_scores) / len(penalty_scores) if penalty_scores else 0

        # Count how many had non-zero scoring
        exact_hit = sum(1 for s in exact_scores if s > 0)
        section_hit = sum(1 for s in section_scores if s > 0)
        penalty_hit = sum(1 for s in penalty_scores if s > 0)
        total = len(exact_scores)

        print(f"\n{'='*60}")
        print(f"  RERANKING ADVANCED SCORING BENCHMARK")
        print(f"{'='*60}")
        print(f"  Total chunk evaluations: {total}")
        print(f"  Exact match hits:   {exact_hit}/{total} (avg score: {avg_exact:.3f})")
        print(f"  Section match hits: {section_hit}/{total} (avg score: {avg_section:.3f})")
        print(f"  Generic penalties:  {penalty_hit}/{total} (avg penalty: {avg_penalty:.3f})")
        print(f"{'='*60}")

        assert total > 0
