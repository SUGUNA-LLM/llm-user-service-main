# app/vector_search.py
from sqlalchemy.orm import Session
from sqlalchemy import text
from src.db_service import models
import logging

logger = logging.getLogger("tax_assistant")

def semantic_search(
    db: Session,
    query_embedding: list,
    top_k: int = 5
):
    """
    Semantic search using pgvector cosine similarity (<=>).
    Normalization: score = 1 / (1 + distance)
    """
    embedding_str = '[' + ','.join(str(float(x)) for x in query_embedding) + ']'
    
    # Balanced fetch from both tables
    sql = text("""
        WITH docs_res AS (
            SELECT id, chunk_text, chunk_metadata, chunk_hash, domain, source_file,
                   embedding <=> (:emb)::vector as distance
            FROM docs_chunks
            WHERE embedding IS NOT NULL
            ORDER BY distance ASC
            LIMIT :k
        ),
        book_res AS (
            SELECT id, chunk_text, chunk_metadata, chunk_hash, 'Books' as domain, source_file,
                   embedding <=> (:emb)::vector as distance
            FROM book_chunks
            WHERE embedding IS NOT NULL
            ORDER BY distance ASC
            LIMIT :k
        )
        SELECT * FROM (
            SELECT id, chunk_text, chunk_metadata, chunk_hash, domain, source_file, distance, 'docs' as source FROM docs_res
            UNION ALL
            SELECT id, chunk_text, chunk_metadata, chunk_hash, domain, source_file, distance, 'book' as source FROM book_res
        ) combined
        ORDER BY distance ASC
        LIMIT :k
    """)

    try:
        db.execute(text("SET statement_timeout = '2s'"))
        rows = db.execute(sql, {"emb": embedding_str, "k": top_k}).fetchall()
    except Exception as e:
        logger.error(f"❌ Vector search error: {e}")
        db.rollback()
        return []

    return [
        {
            "id": f"{r.source}_{r.id}",
            "text": r.chunk_text,
            "content": r.chunk_text,
            "score": 1 / (1 + float(r.distance)),
            "metadata": {
                **(dict(r.chunk_metadata) if r.chunk_metadata else {}),
                "domain": r.domain,
                "source_file": r.source_file,
                "chunk_hash": r.chunk_hash,
                "source": r.source
            }
        }
        for r in rows
    ]

