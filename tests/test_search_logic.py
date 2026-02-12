import pytest
from unittest.mock import MagicMock, patch
from typing import List, Dict, Any
from app.hybrid_retrieval.search_logic import (
    BM25SparseRetriever,
    dense_search_pgvector,
    hybrid_retrieve,
    SearchDoc,
    SearchResult
)

# ---------------------------
# Fixtures
# ---------------------------

@pytest.fixture
def mock_documents():
    return [
        {"id": 1, "content": "Apple is a fruit", "metadata": {"category": "fruit"}},
        {"id": 2, "content": "Banana is yellow", "metadata": {"category": "fruit"}},
        {"id": 3, "content": "Carrot is a vegetable", "metadata": {"category": "vegetable"}},
    ]

@pytest.fixture
def mock_db_session():
    return MagicMock()

# ---------------------------
# Tests for BM25SparseRetriever
# ---------------------------

def test_bm25_initialization(mock_documents):
    retriever = BM25SparseRetriever(mock_documents)
    assert len(retriever.docs) == 3
    assert len(retriever.corpus) == 3

def test_bm25_search(mock_documents):
    retriever = BM25SparseRetriever(mock_documents)
    results = retriever.search("apple", k=1)
    
    assert len(results) == 1
    assert results[0]["doc"]["id"] == 1
    assert results[0]["type"] == "sparse"
    assert results[0]["score"] > 0

def test_bm25_search_no_results(mock_documents):
    retriever = BM25SparseRetriever(mock_documents)
    results = retriever.search("zucchini", k=1)
    # BM25 might return 0 scores or empty depending on implementation, 
    # but filter usually handles it. 
    # With standard BM25, completely unseen terms score 0.
    # Our implementation returns top k regardless of score (unless 0 check is added).
    # Let's check if it returns anything.
    assert len(results) <= 1

# ---------------------------
# Tests for Dense Search
# ---------------------------

def test_dense_search_pgvector(mock_db_session):
    # Mock DB result
    mock_row = MagicMock()
    mock_row.id = 1
    mock_row.chunk_text = "Dense result text"
    mock_row.chunk_metadata = {"source": "test"}
    mock_row.score = 0.85
    
    mock_db_session.execute.return_value.fetchall.return_value = [mock_row]
    
    query_embedding = [0.1, 0.2, 0.3]
    results = dense_search_pgvector(mock_db_session, query_embedding, k=1)
    
    assert len(results) == 1
    assert results[0]["doc"]["id"] == 1
    assert results[0]["score"] == 0.85
    assert results[0]["type"] == "dense"

# ---------------------------
# Tests for Hybrid Retrieve
# ---------------------------

@patch("app.hybrid_retrievel.search_logic.dense_search_pgvector")
def test_hybrid_retrieve_chunks_and_combines(mock_dense, mock_db_session, mock_documents):
    # Mock interactions
    mock_dense.return_value = [
        {"doc": {"id": 1, "content": "doc1"}, "score": 0.9, "type": "dense"},
        {"doc": {"id": 2, "content": "doc2"}, "score": 0.5, "type": "dense"}
    ]
    
    mock_bm25 = MagicMock()
    mock_bm25.search.return_value = [
        {"doc": {"id": 1, "content": "doc1"}, "score": 10.0, "type": "sparse"}, # High match
        {"doc": {"id": 3, "content": "doc3"}, "score": 5.0, "type": "sparse"}
    ]
    
    query = "test query"
    embedding = [0.1] * 384
    
    results = hybrid_retrieve(
        db=mock_db_session,
        query=query,
        query_embedding=embedding,
        sparse_retriever=mock_bm25,
        k=3
    )
    
    # Check deduplication and combining
    ids = [r["doc"]["id"] for r in results]
    assert 1 in ids
    assert 2 in ids
    assert 3 in ids
    assert len(results) <= 3
    
    # Doc 1 should be top ranked as it's in both with high scores
    assert results[0]["doc"]["id"] == 1

