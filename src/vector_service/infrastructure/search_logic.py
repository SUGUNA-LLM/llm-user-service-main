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

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    logger.warning("BM25 not installed. Sparse retrieval disabled.")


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
# 🔹 BM25 Sparse Retriever
# --------------------------------------------------
class BM25SparseRetriever:
    def __init__(self, documents: List[Dict[str, Any]]):
        if not BM25_AVAILABLE:
            raise ImportError("rank-bm25 required")

        self.docs: List[Dict[str, Any]] = []
        self.corpus: List[List[str]] = []

        for d in documents:
            text_content = str(d.get("content") or d.get("text") or "").strip()
            if len(text_content.split()) >= 3:
                self.docs.append(d)
                self.corpus.append(text_content.lower().split())

        if not self.corpus:
            raise ValueError("No valid documents for BM25")

        self.bm25 = BM25Okapi(self.corpus)

    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        tokens = query.lower().split()
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        
        idx: List[int] = []
        if not NUMPY_AVAILABLE:
            # Explicitly type indices as int
            full_idx = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
            # Manual slicing to appease linter
            idx = [full_idx[i] for i in range(min(len(full_idx), k))]
        else:
            # Numpy argsort returns numpy array, convert to simple list of ints
            # Manual slicing on list
            full_idx_np = cast(List[int], np.argsort(scores)[::-1].tolist())
            idx = [full_idx_np[i] for i in range(min(len(full_idx_np), k))]
            
        results: List[SearchResult] = []
        for i in idx:
            doc_data = self.docs[i]
            # Ensure doc conforms to SearchDoc structure
            search_doc: SearchDoc = {
                "id": doc_data.get("id"),
                "content": str(doc_data.get("content") or doc_data.get("text") or ""),
                "text": str(doc_data.get("text") or doc_data.get("content") or ""),
                "metadata": doc_data.get("metadata", {})
            }
            results.append({
                "doc": search_doc,
                "score": float(scores[i]),
                "type": "sparse"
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
    sparse_retriever: Optional[BM25SparseRetriever] = None,
    k: int = 5,
    weight_dense: float = 0.6,
    weight_sparse: float = 0.4,
) -> List[SearchResult]:
    
    dense = dense_search_pgvector(db, query_embedding, k * 2)

    sparse: List[SearchResult] = []
    if sparse_retriever:
        try:
            sparse = sparse_retriever.search(query, k * 2)
            logger.info(f"🔍 Sparse search returned {len(sparse)}")
        except Exception as e:
            logger.warning(f"Sparse retrieval failed: {e}")

    if not sparse:
        logger.info("⚠️ Using dense-only fallback")
        # Manual slicing
        return [dense[i] for i in range(min(len(dense), k))]

    d_scores = _normalize([r["score"] for r in dense])
    s_scores = _normalize([r["score"] for r in sparse])

    # Re-score and combine
    combined: List[SearchResult] = []
    
    # Map dense results
    for i, r in enumerate(dense):
        # Create a new dict to avoid modifying the original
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
        # If no ID, we can't dedup reliably, so keep it? Or skip?
        # Assuming we want to keep at least one if ID is missing.
        # But for valid DB records, ID should exist.
        if doc_id is not None:
             if doc_id in seen_ids:
                 continue
             seen_ids.add(doc_id)
        
        unique_combined.append(item)

    # Slice the result safely for linter
    return [unique_combined[i] for i in range(min(len(unique_combined), k))]


# --------------------------------------------------
# 🔹 Load Documents from Database
# --------------------------------------------------
def load_documents_from_db(db: Session) -> List[Dict[str, Any]]:
    """Load all document chunks from database for sparse retrieval."""
    try:
        rows = db.execute(
            text("SELECT id, chunk_text, metadata FROM document_chunks WHERE chunk_text IS NOT NULL ORDER BY id")
        ).fetchall()
        logger.info(f"📚 Loaded {len(rows)} documents from database")
        return [
            {
                "id": r.id,
                "content": str(r.chunk_text or ""),
                "text": str(r.chunk_text or ""),
                "chunk_text": str(r.chunk_text or ""),
                "metadata": (getattr(r, "metadata", None) or getattr(r, "chunk_metadata", None) or {}),
            }
            for r in rows
        ]
    except Exception as e:
        logger.error(f"❌ Error loading documents from database: {e}", exc_info=True)
        return []
