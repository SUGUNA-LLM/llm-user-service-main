"""
Hybrid retrieval package (dense + sparse).

Combines dense vector search (pgvector) with sparse TF-IDF search for improved retrieval.
"""

from .hybrid_retrievel import (
    hybrid_retrieve,
    dense_search_pgvector,
    TfidfSparseRetriever,
    load_documents_from_db
)

__all__ = [
    "hybrid_retrieve",
    "dense_search_pgvector",
    "TfidfSparseRetriever",
    "load_documents_from_db"
]


