from typing import List, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from sqlalchemy import text
import logging
import json
import os

logger = logging.getLogger("fintax")

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])

# Expected embedding dimension (matches all-MiniLM-L6-v2 model)
EXPECTED_EMBEDDING_DIM = 384

# Initialize embedding model (shared across requests)
try:
    from sentence_transformers import SentenceTransformer
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    EMBEDDING_MODEL_AVAILABLE = True
    logger.info(f"✅ Embedding model loaded: all-MiniLM-L6-v2 (dimension: {EXPECTED_EMBEDDING_DIM})")
except Exception as e:
    EMBEDDING_MODEL_AVAILABLE = False
    embedding_model = None
    logger.warning(f"⚠️ Embedding model not available: {e}")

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
    query_embedding: Optional[List[float]] = None  # Made optional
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
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    logger.warning("BM25 not installed. Sparse retrieval disabled.")


# --------------------------------------------------
# 🔹 BM25 Sparse Retriever
# --------------------------------------------------
class BM25SparseRetriever:
    def __init__(self, documents: List[Dict]):
        if not BM25_AVAILABLE:
            raise ImportError("rank-bm25 required")

        self.docs = []
        self.corpus = []

        for d in documents:
            text = (d.get("content") or d.get("text") or "").strip()
            if len(text.split()) >= 3:
                self.docs.append(d)
                self.corpus.append(text.lower().split())

        if not self.corpus:
            raise ValueError("No valid documents for BM25")

        self.bm25 = BM25Okapi(self.corpus)

    def search(self, query: str, k: int = 5):
        tokens = query.lower().split()
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        if not NUMPY_AVAILABLE:
            idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        else:
            idx = np.argsort(scores)[::-1][:k]
        return [
            {"doc": self.docs[i], "score": float(scores[i]), "type": "sparse"}
            for i in idx
        ]


# --------------------------------------------------
# 🔹 Dense Search
# --------------------------------------------------
def dense_search_pgvector(db: Session, query_embedding: List[float], k: int = 5):
    logger.info(f"🔍 Running dense search with k={k}")
    emb = "[" + ",".join(str(float(x)) for x in query_embedding) + "]"

    sql = text("""
        SELECT id, chunk_text, metadata as chunk_metadata,
               1 - (embedding <=> (:emb)::vector) AS score
        FROM document_chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> (:emb)::vector
        LIMIT :k
    """)

    try:
        rows = db.execute(sql, {"emb": emb, "k": k}).fetchall()
    except Exception as e:
        logger.error(f"❌ Dense search error: {e}", exc_info=True)
        db.rollback()
        raise

    logger.info(f"📊 Dense search returned {len(rows)} rows")

    return [
        {
            "doc": {
                "id": r.id,
                "content": r.chunk_text,
                "text": r.chunk_text,
                "metadata": r.chunk_metadata if r.chunk_metadata else {},
            },
            "score": float(r.score),
            "type": "dense",
        }
        for r in rows
    ]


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
):
    dense = dense_search_pgvector(db, query_embedding, k * 2)

    sparse = []
    if sparse_retriever:
        try:
            sparse = sparse_retriever.search(query, k * 2)
            logger.info(f"🔍 Sparse search returned {len(sparse)}")
        except Exception as e:
            logger.warning(f"Sparse retrieval failed: {e}")

    if not sparse:
        logger.info("⚠️ Using dense-only fallback")
        return dense[:k]

    d_scores = _normalize([r["score"] for r in dense])
    s_scores = _normalize([r["score"] for r in sparse])

    combined = []
    for i, r in enumerate(dense):
        combined.append({"doc": r["doc"], "score": d_scores[i] * weight_dense})
    for i, r in enumerate(sparse):
        combined.append({"doc": r["doc"], "score": s_scores[i] * weight_sparse})

    combined.sort(key=lambda x: x["score"], reverse=True)
    return combined[:k]


# --------------------------------------------------
# 🔹 Normalize
# --------------------------------------------------
def _normalize(scores: List[float]):
    if not scores:
        return []
    if not NUMPY_AVAILABLE:
        if len(scores) == 1:
            return [1.0]
        min_s, max_s = min(scores), max(scores)
        if max_s - min_s < 1e-9:
            return [1.0] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]
    arr = np.array(scores)
    if arr.max() - arr.min() < 1e-9:
        return [1.0] * len(arr)
    return list((arr - arr.min()) / (arr.max() - arr.min()))


# --------------------------------------------------
# 🔹 Load Documents from Database
# --------------------------------------------------
def load_documents_from_db(db: Session) -> List[Dict]:
    """Load all document chunks from database for sparse retrieval."""
    try:
        rows = db.execute(
            text("SELECT id, chunk_text, metadata FROM document_chunks WHERE chunk_text IS NOT NULL ORDER BY id")
        ).fetchall()
        logger.info(f"📚 Loaded {len(rows)} documents from database")
        return [
            {
                "id": r.id,
                "content": r.chunk_text,
                "text": r.chunk_text,
                "chunk_text": r.chunk_text,
                "metadata": (getattr(r, "metadata", None) or getattr(r, "chunk_metadata", None) or {}),
            }
            for r in rows
        ]
    except Exception as e:
        logger.error(f"❌ Error loading documents from database: {e}", exc_info=True)
        return []


# --------------------------------------------------
# 🚀 FASTAPI ENDPOINT
# --------------------------------------------------
@router.post("/search", response_model=RetrievalResponse)
def search_endpoint(payload: RetrievalRequest, db: Session = Depends(get_db)):
    # #region agent log
    log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), '.cursor', 'debug.log')
    try:
        with open(log_path, 'a') as f:
            f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"hybrid_retrievel.py:search_endpoint","message":"Endpoint called","data":{"query":payload.query[:50],"has_embedding":payload.query_embedding is not None,"embedding_dim":len(payload.query_embedding) if payload.query_embedding else None},"timestamp":int(__import__('time').time()*1000)}) + '\n')
    except: pass
    # #endregion
    try:
        # Auto-generate embedding if not provided OR if dimension is wrong
        query_embedding = payload.query_embedding
        needs_regeneration = False
        
        if query_embedding is None:
            needs_regeneration = True
            # #region agent log
            try:
                with open(log_path, 'a') as f:
                    f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"hybrid_retrievel.py:search_endpoint","message":"Embedding not provided, will auto-generate","data":{"model_available":EMBEDDING_MODEL_AVAILABLE},"timestamp":int(__import__('time').time()*1000)}) + '\n')
            except: pass
            # #endregion
        elif len(query_embedding) != EXPECTED_EMBEDDING_DIM:
            # Wrong dimension - auto-generate instead
            needs_regeneration = True
            # #region agent log
            try:
                with open(log_path, 'a') as f:
                    f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"A","location":"hybrid_retrievel.py:search_endpoint","message":"Wrong dimension detected, will auto-generate","data":{"provided_dim":len(query_embedding),"expected_dim":EXPECTED_EMBEDDING_DIM},"timestamp":int(__import__('time').time()*1000)}) + '\n')
            except: pass
            # #endregion
            logger.warning(f"⚠️ Invalid embedding dimension: {len(query_embedding)}. Expected {EXPECTED_EMBEDDING_DIM}. Auto-generating from query text.")
        
        if needs_regeneration:
            if not EMBEDDING_MODEL_AVAILABLE:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"query_embedding is required when embedding model is not available. "
                        f"Please provide a {EXPECTED_EMBEDDING_DIM}-dimensional vector or ensure "
                        "sentence-transformers is installed."
                    )
                )
            
            logger.info(f"🔄 Auto-generating embedding for query: {payload.query[:50]}...")
            query_embedding = embedding_model.encode(payload.query).tolist()
            # #region agent log
            try:
                with open(log_path, 'a') as f:
                    f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"C","location":"hybrid_retrievel.py:search_endpoint","message":"Embedding auto-generated","data":{"dimension":len(query_embedding),"expected":EXPECTED_EMBEDDING_DIM},"timestamp":int(__import__('time').time()*1000)}) + '\n')
            except: pass
            # #endregion
            logger.info(f"✅ Generated {len(query_embedding)}-dimensional embedding")
        
        sparse_retriever = None

        if payload.use_sparse and BM25_AVAILABLE:
            docs = load_documents_from_db(db)
            if docs:
                sparse_retriever = BM25SparseRetriever(docs)
                logger.info(f"📚 BM25 index built with {len(docs)} docs")

        results = hybrid_retrieve(
            db=db,
            query=payload.query,
            query_embedding=query_embedding,
            sparse_retriever=sparse_retriever,
            k=payload.k,
        )
        
        # #region agent log
        try:
            with open(log_path, 'a') as f:
                f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"A","location":"hybrid_retrievel.py:search_endpoint","message":"Search successful","data":{"results_count":len(results)},"timestamp":int(__import__('time').time()*1000)}) + '\n')
        except: pass
        # #endregion

        return {"results": results}

    except HTTPException:
        raise
    except Exception as e:
        error_msg = str(e)
        # #region agent log
        try:
            with open(log_path, 'a') as f:
                f.write(json.dumps({"sessionId":"debug-session","runId":"run1","hypothesisId":"D","location":"hybrid_retrievel.py:search_endpoint","message":"Error caught","data":{"error":error_msg[:200]},"timestamp":int(__import__('time').time()*1000)}) + '\n')
        except: pass
        # #endregion
        # Check for dimension mismatch error
        if "different vector dimensions" in error_msg or "dimension" in error_msg.lower():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Vector dimension mismatch: {error_msg}. "
                    f"Please provide a {EXPECTED_EMBEDDING_DIM}-dimensional embedding vector "
                    f"generated using SentenceTransformer('all-MiniLM-L6-v2'), or omit query_embedding "
                    "to auto-generate it from the query text."
                )
            )
        logger.error(f"Retrieval failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
