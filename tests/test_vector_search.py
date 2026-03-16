"""
Tests for src/vector_service/infrastructure/ — semantic search, BM25, hybrid retrieval.
"""
import pytest
from unittest.mock import MagicMock, patch


class TestBM25SparseRetriever:
    def test_initialization(self, mock_settings):
        from src.vector_service.infrastructure.search_logic import BM25SparseRetriever
        docs = [
            {"id": 1, "content": "GST input tax credit eligibility", "metadata": {}},
            {"id": 2, "content": "Income tax deduction Section 80C", "metadata": {}},
            {"id": 3, "content": "TDS on rent payment Section 194I", "metadata": {}},
        ]
        retriever = BM25SparseRetriever(docs)
        assert len(retriever.docs) == 3
        assert len(retriever.corpus) == 3

    def test_search_returns_results(self, mock_settings):
        from src.vector_service.infrastructure.search_logic import BM25SparseRetriever
        docs = [
            {"id": 1, "content": "GST input tax credit eligibility", "metadata": {}},
            {"id": 2, "content": "Income tax return filing deadline", "metadata": {}},
            {"id": 3, "content": "TDS deduction on salary payment", "metadata": {}},
        ]
        retriever = BM25SparseRetriever(docs)
        results = retriever.search("GST credit", k=2)
        assert len(results) <= 2
        assert all("doc" in r for r in results)
        assert all("score" in r for r in results)

    def test_search_top_result_relevance(self, mock_settings):
        from src.vector_service.infrastructure.search_logic import BM25SparseRetriever
        docs = [
            {"id": 1, "content": "Apple is a fruit", "metadata": {}},
            {"id": 2, "content": "Banana is yellow fruit", "metadata": {}},
            {"id": 3, "content": "Carrot is a vegetable", "metadata": {}},
        ]
        retriever = BM25SparseRetriever(docs)
        results = retriever.search("apple fruit", k=1)
        assert len(results) >= 1
        assert results[0]["doc"]["id"] == 1

    def test_empty_documents_raises(self, mock_settings):
        from src.vector_service.infrastructure.search_logic import BM25SparseRetriever
        with pytest.raises((ValueError, Exception)):
            BM25SparseRetriever([])


class TestDenseSearchPgvector:
    def test_returns_correct_format(self, mock_settings, mock_db):
        from src.vector_service.infrastructure.search_logic import dense_search_pgvector
        mock_row = MagicMock()
        mock_row.id = 1
        mock_row.chunk_text = "GST input tax credit"
        mock_row.chunk_metadata = {"source": "test.pdf"}
        mock_row.score = 0.92
        mock_db.execute.return_value.fetchall.return_value = [mock_row]

        results = dense_search_pgvector(mock_db, [0.1] * 384, k=5)
        assert len(results) == 1
        assert results[0]["doc"]["id"] == 1
        assert results[0]["score"] == 0.92
        assert results[0]["type"] == "dense"


class TestSemanticSearch:
    def test_returns_chunk_list(self, mock_settings, mock_db):
        from src.vector_service.infrastructure.vector_search import semantic_search
        mock_row = MagicMock()
        mock_row.id = 1
        mock_row.chunk_text = "Section 16 CGST input tax credit"
        mock_row.chunk_metadata = {"source": "cgst.pdf"}
        mock_db.execute.return_value.fetchall.return_value = [mock_row]

        results = semantic_search(mock_db, [0.1] * 384, top_k=5)
        assert len(results) == 1
        assert results[0]["id"] == 1
        assert results[0]["text"] == "Section 16 CGST input tax credit"
        assert "content" in results[0]
        assert "metadata" in results[0]


class TestNormalize:
    def test_normalize_scores(self, mock_settings):
        from src.vector_service.infrastructure.search_logic import _normalize
        scores = [0.5, 1.0, 0.0, 0.75]
        normalized = _normalize(scores)
        assert len(normalized) == 4
        assert max(normalized) <= 1.0
        assert min(normalized) >= 0.0

    def test_normalize_all_same(self, mock_settings):
        from src.vector_service.infrastructure.search_logic import _normalize
        scores = [0.5, 0.5, 0.5]
        normalized = _normalize(scores)
        assert len(normalized) == 3

    def test_normalize_empty(self, mock_settings):
        from src.vector_service.infrastructure.search_logic import _normalize
        normalized = _normalize([])
        assert normalized == []


class TestHybridRetrieve:
    @patch("src.vector_service.infrastructure.search_logic.dense_search_pgvector")
    def test_combines_dense_and_sparse(self, mock_dense, mock_settings, mock_db):
        from src.vector_service.infrastructure.search_logic import hybrid_retrieve, BM25SparseRetriever

        mock_dense.return_value = [
            {"doc": {"id": 1, "content": "doc1", "metadata": {}}, "score": 0.9, "type": "dense"},
            {"doc": {"id": 2, "content": "doc2", "metadata": {}}, "score": 0.5, "type": "dense"},
        ]
        mock_bm25 = MagicMock(spec=BM25SparseRetriever)
        mock_bm25.search.return_value = [
            {"doc": {"id": 1, "content": "doc1", "metadata": {}}, "score": 10.0, "type": "sparse"},
            {"doc": {"id": 3, "content": "doc3", "metadata": {}}, "score": 5.0, "type": "sparse"},
        ]

        results = hybrid_retrieve(mock_db, "test query", [0.1] * 384, mock_bm25, k=3)
        ids = [r["doc"]["id"] for r in results]
        assert 1 in ids  # Present in both
        assert len(results) <= 3

    @patch("src.vector_service.infrastructure.search_logic.dense_search_pgvector")
    def test_dense_only_when_no_sparse(self, mock_dense, mock_settings, mock_db):
        from src.vector_service.infrastructure.search_logic import hybrid_retrieve

        mock_dense.return_value = [
            {"doc": {"id": 1, "content": "doc1", "metadata": {}}, "score": 0.9, "type": "dense"},
        ]
        results = hybrid_retrieve(mock_db, "test", [0.1] * 384, None, k=5)
        assert len(results) >= 1
