from typing import List, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import text
import logging

logger = logging.getLogger("fintax")

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])

# ---------------------------
# DB Dependency
# ---------------------------
def get_db():
    from app.database import SessionLocal
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ---------------------------
# Request / Response Models
# ---------------------------
class RetrievalRequest(BaseModel):
    query: str
    query_embedding: List[float]
    k: int = 5
    use_sparse: bool = True

class RetrievalResponse(BaseModel):
    results: List[Dict]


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
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("sklearn not available. Hybrid retrieval will use dense search only.")


# --------------------------------------------------
# 🔹 TF-IDF Sparse Retriever
# --------------------------------------------------
class TfidfSparseRetriever:
    def __init__(self, documents: List[Dict]):
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for sparse retrieval")

        self.filtered_docs = []
        self.texts = []

        for d in documents:
            text = d.get("content") or d.get("text") or ""
            text = text.strip()
            if len(text.split()) >= 3:
                self.texts.append(text)
                self.filtered_docs.append(d)

        if not self.texts:
            raise ValueError("No valid text available for TF-IDF indexing")

        self.documents = self.filtered_docs

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=30000,
            ngram_range=(1, 2)
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, query: str, k: int = 5):
        query_vec = self.vectorizer.transform([query])
        scores = (query_vec @ self.tfidf_matrix.T).toarray().flatten()

        top_idx = scores.argsort()[::-1][:k]

        results = []
        for idx in top_idx:
            results.append({
                "doc": self.documents[idx],
                "score": float(scores[idx]),
                "type": "sparse"
            })
        return results


# --------------------------------------------------
# 🔹 Dense Search
# --------------------------------------------------
def dense_search_pgvector(
    db: Session,
    query_embedding: List[float],
    k: int = 5
):
    logger.info(f"🔍 Running dense search with k={k}")
    logger.info(f"📐 Embedding dim = {len(query_embedding)}")

    embedding_str = '[' + ','.join(str(float(x)) for x in query_embedding) + ']'

    sql = text("""
        SELECT id, chunk_text, metadata as chunk_metadata,
               1 - (embedding <=> (:emb)::vector) AS score
        FROM document_chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> (:emb)::vector
        LIMIT :k
    """)

    try:
        rows = db.execute(sql, {
            "emb": embedding_str,
            "k": k
        }).fetchall()
    except Exception as e:
        logger.error(f"❌ Dense search error: {e}", exc_info=True)
        db.rollback()
        raise

    logger.info(f"📊 Dense search returned {len(rows)} rows")

    results = []
    for r in rows:
        results.append({
            "doc": {
                "id": r.id,
                "content": r.chunk_text,
                "text": r.chunk_text,
                "metadata": r.chunk_metadata if r.chunk_metadata else {}
            },
            "score": float(r.score),
            "type": "dense"
        })

    return results


# --------------------------------------------------
# 🔹 Score Normalization
# --------------------------------------------------
def _normalize(scores: List[float]):
    if not scores:
        return []

    if not NUMPY_AVAILABLE:
        if len(scores) == 1:
            return [1.0]
        min_score = min(scores)
        max_score = max(scores)
        if max_score - min_score < 1e-9:
            return [1.0] * len(scores)
        return [(s - min_score) / (max_score - min_score) for s in scores]

    arr = np.array(scores)
    if arr.max() - arr.min() < 1e-9:
        return [1.0] * len(arr)

    return list((arr - arr.min()) / (arr.max() - arr.min()))


# --------------------------------------------------
# 🔹 Hybrid Retrieval
# --------------------------------------------------
def hybrid_retrieve(
    db: Session,
    query: str,
    query_embedding: List[float],
    sparse_retriever: Optional[TfidfSparseRetriever] = None,
    k: int = 5,
    weight_dense: float = 0.6,
    weight_sparse: float = 0.4,
    use_sparse: bool = True
):
    dense_results = dense_search_pgvector(db, query_embedding, k * 2)

    sparse_results = []
    if use_sparse and sparse_retriever and SKLEARN_AVAILABLE:
        try:
            sparse_results = sparse_retriever.search(query, k * 2)
        except Exception as e:
            logger.warning(f"Sparse retrieval failed: {e}")
            use_sparse = False

    if not dense_results and not sparse_results:
        logger.error("❌ Both dense and sparse retrieval returned 0 results")
        return []

    if not sparse_results:
        return [
            {
                "doc": r["doc"],
                "final_score": r["score"],
                "source": "dense"
            }
            for r in dense_results[:k]
        ]

    dense_norm = _normalize([r["score"] for r in dense_results])
    sparse_norm = _normalize([r["score"] for r in sparse_results])

    combined = []

    for i, r in enumerate(dense_results):
        combined.append({
            "doc": r["doc"],
            "final_score": dense_norm[i] * weight_dense,
            "source": "dense"
        })

    for i, r in enumerate(sparse_results):
        combined.append({
            "doc": r["doc"],
            "final_score": sparse_norm[i] * weight_sparse,
            "source": "sparse"
        })

    combined.sort(key=lambda x: x["final_score"], reverse=True)

    seen = set()
    unique = []

    for item in combined:
        content = item["doc"].get("content") or item["doc"].get("text", "")
        key = content[:100] if content else ""
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
        if len(unique) >= k:
            break

    return unique


# --------------------------------------------------
# 🔹 Load Documents from Database
# --------------------------------------------------
def load_documents_from_db(db: Session) -> List[Dict]:
    """Load all document chunks from database for sparse retrieval."""
    try:
        sql = text("""
            SELECT id, chunk_text, metadata
            FROM document_chunks
            WHERE chunk_text IS NOT NULL
            ORDER BY id
        """)
        
        rows = db.execute(sql).fetchall()
        logger.info(f"📚 Loaded {len(rows)} documents from database")
        
        documents = []
        for r in rows:
            documents.append({
                "id": r.id,
                "content": r.chunk_text,
                "text": r.chunk_text,
                "chunk_text": r.chunk_text,
                "metadata": r.metadata if r.metadata else {}
            })
        
        return documents
    except Exception as e:
        logger.error(f"❌ Error loading documents from database: {e}", exc_info=True)
        return []


# --------------------------------------------------
# 🚀 FASTAPI ENDPOINT
# --------------------------------------------------
@router.post("/search", response_model=RetrievalResponse)
def search_endpoint(payload: RetrievalRequest, db: Session = Depends(get_db)):
    try:
        results = hybrid_retrieve(
            db=db,
            query=payload.query,
            query_embedding=payload.query_embedding,
            k=payload.k,
            use_sparse=payload.use_sparse
        )
        return {"results": results}
    except Exception as e:
        logger.error(f"Retrieval failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
