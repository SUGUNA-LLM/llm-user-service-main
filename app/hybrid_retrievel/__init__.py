"""
Hybrid retrieval package (dense + sparse).

Combines dense vector search (pgvector) with sparse BM25 search for improved retrieval.
"""

from .hybrid_retrievel import (
    hybrid_retrieve,
    dense_search_pgvector,
    BM25SparseRetriever,
    load_documents_from_db,
    BM25_AVAILABLE,
)

__all__ = [
    "hybrid_retrieve",
    "dense_search_pgvector",
    "BM25SparseRetriever",
    "load_documents_from_db",
    "BM25_AVAILABLE",
]


