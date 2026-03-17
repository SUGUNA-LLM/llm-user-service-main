from typing import List, Dict, Optional, Any, TypedDict, Union, cast
from sqlalchemy.orm import Session
from sqlalchemy import text
import logging
import os

logger = logging.getLogger("fintax")

# ---------------------------
# Optional Libraries
# ---------------------------
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    logger.warning("numpy not available. Hybrid retrieval normalization will be limited.")

# rank_bm25 removed as we now use PostgreSQL FTS


# ---------------------------
# Type Definitions
# ---------------------------
class SearchDoc(TypedDict, total=False):
    id: Optional[Any]
    content: str
    text: str
    metadata: Dict[str, Any]

class SearchResult(TypedDict):
    doc: SearchDoc
    score: float
    type: str


# --------------------------------------------------
# 🔹 Sparse Search (PostgreSQL FTS)
# --------------------------------------------------
def sparse_search_postgres(db: Session, query: str, k: int = 5) -> List[SearchResult]:
    """
    Run keyword search using PostgreSQL Full Text Search.
    Uses 'plainto_tsquery' for simple natural language queries.
    """
    logger.info(f"🔍 Running sparse search (FTS) with k={k}")
    
    # query_str needs to be cleaned for SQL if needed, but websearch_to_tsquery handles most cases
    sql = text("""
        SELECT id, chunk_text, metadata as chunk_metadata,
               ts_rank_cd(search_vector, websearch_to_tsquery('english', :query)) AS score
        FROM document_chunks
        WHERE search_vector @@ websearch_to_tsquery('english', :query)
        ORDER BY score DESC
        LIMIT :k
    """)

    try:
        rows = db.execute(sql, {"query": query, "k": k}).fetchall()
    except Exception as e:
        logger.error(f"❌ Sparse search error: {e}", exc_info=True)
        db.rollback()
        raise

    logger.info(f"📊 Sparse search returned {len(rows)} rows")

    results: List[SearchResult] = []
    for r in rows:
        results.append({
            "doc": {
                "id": r.id,
                "content": str(r.chunk_text or ""),
                "text": str(r.chunk_text or ""),
                "metadata": dict(r.chunk_metadata) if r.chunk_metadata else {},
            },
            "score": float(r.score),
            "type": "sparse",
        })
    return results


# --------------------------------------------------
# 🔹 Dense Search
# --------------------------------------------------
def dense_search_pgvector(db: Session, query_embedding: List[float], k: int = 5) -> List[SearchResult]:
    logger.info(f"🔍 Running dense search with k={k}")
    # Format embedding as string for SQL vector
    emb_str = "[" + ",".join(str(float(x)) for x in query_embedding) + "]"

    sql = text("""
        SELECT id, chunk_text, metadata as chunk_metadata,
               1 - (embedding <=> (:emb)::vector) AS score
        FROM document_chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> (:emb)::vector
        LIMIT :k
    """)

    try:
        rows = db.execute(sql, {"emb": emb_str, "k": k}).fetchall()
    except Exception as e:
        logger.error(f"❌ Dense search error: {e}", exc_info=True)
        db.rollback()
        raise

    logger.info(f"📊 Dense search returned {len(rows)} rows")

    results: List[SearchResult] = []
    for r in rows:
        results.append({
            "doc": {
                "id": r.id,
                "content": str(r.chunk_text or ""),
                "text": str(r.chunk_text or ""),
                "metadata": dict(r.chunk_metadata) if r.chunk_metadata else {},
            },
            "score": float(r.score),
            "type": "dense",
        })
    return results


# --------------------------------------------------
# 🔹 Normalize
# --------------------------------------------------
def _normalize(scores: List[float]) -> List[float]:
    if not scores:
        return []
    if not NUMPY_AVAILABLE:
        if len(scores) == 1:
            return [1.0]
        min_s, max_s = min(scores), max(scores)
        if max_s - min_s < 1e-9:
            return [1.0] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]
    
    # Use numpy if available
    arr = np.array(scores)
    if arr.max() - arr.min() < 1e-9:
        return [1.0] * len(arr)
    # Convert numpy array calc to list explicitly
    return cast(List[float], ((arr - arr.min()) / (arr.max() - arr.min())).tolist())


# --------------------------------------------------
# 🔹 Hybrid Retrieval
# --------------------------------------------------
def hybrid_retrieve(
    db: Session,
    query: str,
    query_embedding: List[float],
    sparse_retriever: Any = None, # Kept for backward compatibility but ignored
    k: int = 5,
    weight_dense: float = 0.6,
    weight_sparse: float = 0.4,
) -> List[SearchResult]:
    
    dense = dense_search_pgvector(db, query_embedding, k * 2)

    sparse: List[SearchResult] = []
    try:
        sparse = sparse_search_postgres(db, query, k * 2)
        logger.info(f"🔍 Sparse search returned {len(sparse)}")
    except Exception as e:
        logger.warning(f"Sparse retrieval failed: {e}")

    if not sparse:
        logger.info("⚠️ Using dense-only fallback")
        # Use manual slicing to satisfy some linter versions
        return [dense[i] for i in range(min(len(dense), k))]

    d_scores = _normalize([r["score"] for r in dense])
    s_scores = _normalize([r["score"] for r in sparse])

    # Re-score and combine
    combined: List[SearchResult] = []
    
    # Map dense results
    for i, r in enumerate(dense):
        new_res = r.copy()
        new_res["score"] = d_scores[i] * weight_dense
        combined.append(new_res)
        
    # Map sparse results
    for i, r in enumerate(sparse):
        new_res = r.copy()
        new_res["score"] = s_scores[i] * weight_sparse
        combined.append(new_res)

    # Sort descending by score
    combined.sort(key=lambda x: x["score"], reverse=True)
    
    # Deduplicate by document ID
    seen_ids = set()
    unique_combined: List[SearchResult] = []
    
    for item in combined:
        doc_id = item["doc"].get("id")
        if doc_id is not None:
             if doc_id in seen_ids:
                 continue
             seen_ids.add(doc_id)
        
        unique_combined.append(item)

    # Slice the result safely for linter
    return [unique_combined[i] for i in range(min(len(unique_combined), k))]

