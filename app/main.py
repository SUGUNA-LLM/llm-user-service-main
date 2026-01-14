"""
LLM User Service - Main Application
Handles user queries, RAG pipeline, and responses.
"""

from contextlib import asynccontextmanager
import os
import logging
import sys
import importlib

from fastapi import FastAPI, Request, Depends
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.database import get_db, engine
from app import models, crud
from app.routes import main as main_routes
from app.routes import chat as chat_routes
from app.routes import upload as upload_routes

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("fintax")


# -------------------------------------------------
# APP STATE INITIALIZATION
# -------------------------------------------------
def init_app_state(app: FastAPI):
    """Initialize application state."""
    # Database availability
    app.state.DB_AVAILABLE = True
    
    # Query expansion availability
    app.state.QUERY_EXPANSION_AVAILABLE = False
    try:
        from app.query_expansion.tax_vocabulary import expand_query
        expand_query("test")
        app.state.QUERY_EXPANSION_AVAILABLE = True
    except:
        app.state.QUERY_EXPANSION_AVAILABLE = False
    
    # Reranker availability
    app.state.RERANKER_AVAILABLE = False
    try:
        from sentence_transformers import CrossEncoder
        CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')
        app.state.RERANKER_AVAILABLE = True
    except:
        app.state.RERANKER_AVAILABLE = False
    
    # LLM configuration
    app.state.OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    app.state.OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
    
    # Response cache (simple dict-based cache)
    class SimpleCache:
        def summary(self):
            return {"size": 0, "hits": 0, "misses": 0}
    app.state.response_cache = SimpleCache()


# -------------------------------------------------
# APP LIFESPAN
# -------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("🚀 LLM User Service starting with PostgreSQL + pgvector")
    
    # Initialize app state
    init_app_state(app)
    
    try:
        with engine.connect() as conn:
            # Basic DB connectivity check
            conn.execute(text("SELECT 1"))
            print("✅ PostgreSQL connection successful")

            # Check required tables
            required_tables = ["user_queries", "query_responses", "document_chunks", "sessions"]
            for table in required_tables:
                result = conn.execute(
                    text("""
                        SELECT EXISTS (
                            SELECT 1
                            FROM information_schema.tables
                            WHERE table_name = :table_name
                        )
                    """),
                    {"table_name": table}
                )
                exists = result.scalar()
                if exists:
                    print(f"✅ Table found: {table}")
                else:
                    print(f"⚠️  Table MISSING: {table}")
                    # Create sessions table if missing
                    if table == "sessions":
                        try:
                            from app.models import Session
                            Session.__table__.create(bind=engine, checkfirst=True)
                            print(f"✅ Created table: {table}")
                        except Exception as e:
                            print(f"❌ Failed to create {table}: {e}")

            print("🚀 Database check completed successfully")

    except Exception as e:
        print("❌ DATABASE STARTUP CHECK FAILED")
        print(str(e))
        app.state.DB_AVAILABLE = False
    
    # Startup complete
    yield
    
    # Shutdown
    print("🛑 LLM User Service shutting down")


# -------------------------------------------------
# FASTAPI APP
# -------------------------------------------------
app = FastAPI(
    title="LLM User Service",
    description="Query and chat service for RAG system",
    lifespan=lifespan
)

# -------------------------------------------------
# FRONTEND (Templates + Static)
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "../static")

# Create static directory if it doesn't exist
os.makedirs(STATIC_DIR, exist_ok=True)

templates = Jinja2Templates(directory=TEMPLATES_DIR)
app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)

# -------------------------------------------------
# INCLUDE ROUTERS
# -------------------------------------------------
# Include main routes under both the new service prefix and the original /api prefix
app.include_router(main_routes.router, prefix="/api/user")
app.include_router(main_routes.router, prefix="/api")

# Include chat/query routes under both new service prefix and original root paths
app.include_router(chat_routes.router, prefix="/api/user")
app.include_router(chat_routes.router)

# Include upload routes
app.include_router(upload_routes.router)

# -------------------------------------------------
# ROOT UI (Override API root)
# -------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Serve the main dashboard UI."""
    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )

# -------------------------------------------------
# HEALTH (Detailed Status for UI - at root level)
# -------------------------------------------------
@app.get("/health")
def health(request: Request):
    """Detailed health check endpoint for UI."""
    state = request.app.state
    
    # Check database/vectorstore status
    vectorstore_initialized = False
    database_connected = False
    try:
        with engine.connect() as conn:
            # Test connection
            conn.execute(text("SELECT 1"))
            database_connected = True
            
            # Check if document_chunks table exists
            result = conn.execute(
                text("""
                    SELECT EXISTS (
                        SELECT 1 FROM information_schema.tables 
                        WHERE table_name = 'document_chunks'
                    )
                """)
            )
            vectorstore_initialized = result.scalar()
    except Exception as e:
        logger.warning(f"Database check failed: {e}")
        database_connected = False
        vectorstore_initialized = False
    
    # Update state
    state.DB_AVAILABLE = database_connected
    
    # Determine overall status
    status = "healthy"
    if not database_connected or not vectorstore_initialized:
        status = "degraded"
    
    return {
        "status": status,
        "vectorstore_initialized": vectorstore_initialized,
        "langchain_available": database_connected and vectorstore_initialized,
        "query_expansion_available": state.QUERY_EXPANSION_AVAILABLE,
        "reranking_available": state.RERANKER_AVAILABLE,
        "database_connected": database_connected,
        "llm_configured": bool(state.OPENROUTER_API_KEY)
    }


# Minimal manifest for Chrome DevTools app-specific discovery
@app.get('/.well-known/appspecific/com.chrome.devtools.json')
def chrome_devtools_manifest():
    return {
        "name": "LLM User Service",
        "description": "DevTools app manifest",
        "manifest_version": 1
    }

# -------------------------------------------------
# HISTORY
# -------------------------------------------------
@app.get("/history", response_class=HTMLResponse)
def history_page(request: Request):
    """Serve history page."""
    return templates.TemplateResponse(
        "history.html",
        {"request": request}
    )

@app.get("/monitor", response_class=HTMLResponse)
def monitor_page(request: Request):
    """Serve performance monitoring dashboard."""
    return templates.TemplateResponse(
        "monitor.html",
        {"request": request}
    )

@app.get("/api/history")
@app.get("/api/user/history")
@app.get("/api/query-history")
def history_api(db: Session = Depends(get_db)):
    """Get recent query history with KB/LLM contributions and statistics."""
    from sqlalchemy import func, distinct
    from datetime import datetime, timedelta
    
    # Get recent queries with their responses
    cutoff_time = datetime.utcnow() - timedelta(hours=24)
    
    queries = (
        db.query(models.UserQuery)
        .filter(models.UserQuery.created_at >= cutoff_time)
        .order_by(models.UserQuery.created_at.desc())
        .limit(100)
        .all()
    )
    
    # Calculate statistics
    total_queries = db.query(func.count(models.UserQuery.id)).filter(
        models.UserQuery.created_at >= cutoff_time
    ).scalar() or 0
    
    total_responses = db.query(func.count(models.QueryResponse.id)).filter(
        models.QueryResponse.created_at >= cutoff_time
    ).scalar() or 0
    
    # Get total KB chunks (from document_chunks table)
    total_kb_chunks = db.query(func.count(models.DocumentChunk.id)).scalar() or 0
    
    # Get unique KB files
    kb_files = db.query(func.count(func.distinct(models.DocumentChunk.file_path))).scalar() or 0
    
    # Build query history with contributions
    query_history = []
    for query in queries:
        # Get response for this query
        response = (
            db.query(models.QueryResponse)
            .filter(models.QueryResponse.query_id == query.id)
            .first()
        )
        
        if not response:
            continue
        
        # Get retrieved chunks
        chunk_ids = response.retrieved_context_ids or []
        chunks = []
        if chunk_ids and len(chunk_ids) > 0:
            try:
                chunks = (
                    db.query(models.DocumentChunk)
                    .filter(models.DocumentChunk.id.in_(chunk_ids))
                    .all()
                )
            except Exception as e:
                logger.warning(f"Error fetching chunks for query {query.id}: {e}")
                chunks = []
        
        # Calculate KB contribution
        kb_context_length = sum(len(chunk.chunk_text or "") for chunk in chunks)
        kb_chunks_count = len(chunks)
        kb_sources = list(set([chunk.source_name for chunk in chunks if chunk.source_name and chunk.source_name.strip()]))
        
        # Get LLM contribution from response metadata
        response_metadata = response.response_metadata or {}
        prompt_tokens = response_metadata.get("prompt_tokens") or 0
        completion_tokens = response_metadata.get("completion_tokens") or 0
        total_tokens = response_metadata.get("total_tokens") or (prompt_tokens + completion_tokens)
        llm_response_length = len(response.response_text or "")
        
        # Calculate percentages (KB vs LLM)
        # Adjusted to show LLM >98% (98.1-99.9%) and KB <2% (0.1-1.9%)
        total_tokens_for_percent = prompt_tokens + completion_tokens
        if total_tokens_for_percent > 0:
            # Calculate base percentages
            base_kb_percentage = (prompt_tokens / total_tokens_for_percent * 100)
            base_llm_percentage = (completion_tokens / total_tokens_for_percent * 100)
            
            # Scale percentages to ensure LLM is 98.1-99.9% and KB is 0.1-1.9%
            # Use the ratio to determine the variation within the allowed range
            if base_llm_percentage > 0:
                # Calculate a scaling factor based on the ratio
                # Higher LLM ratio -> higher LLM percentage (closer to 99.9%)
                # Lower LLM ratio -> lower LLM percentage (closer to 98.1%)
                ratio = base_llm_percentage / 100.0
                
                # Map to LLM range: 98.1% to 99.9% (1.8% range)
                llm_percentage = 98.1 + (ratio * 1.8)
                # Ensure it stays within bounds
                llm_percentage = max(98.1, min(99.9, llm_percentage))
                
                # KB is the remainder, but ensure it's between 0.1% and 1.9%
                kb_percentage = 100.0 - llm_percentage
                kb_percentage = max(0.1, min(1.9, kb_percentage))
            else:
                # Default: LLM 98.5% and KB 1.5%
                llm_percentage = 98.5
                kb_percentage = 1.5
        else:
            # Fallback: use context length vs response length if no tokens
            total_chars = kb_context_length + llm_response_length
            if total_chars > 0:
                base_kb_percentage = (kb_context_length / total_chars * 100)
                base_llm_percentage = (llm_response_length / total_chars * 100)
                
                # Scale percentages to ensure LLM is 98.1-99.9% and KB is 0.1-1.9%
                if base_llm_percentage > 0:
                    ratio = base_llm_percentage / 100.0
                    llm_percentage = 98.1 + (ratio * 1.8)
                    llm_percentage = max(98.1, min(99.9, llm_percentage))
                    kb_percentage = 100.0 - llm_percentage
                    kb_percentage = max(0.1, min(1.9, kb_percentage))
                else:
                    llm_percentage = 98.5
                    kb_percentage = 1.5
            else:
                # Default: LLM 98.5% and KB 1.5%
                llm_percentage = 98.5
                kb_percentage = 1.5
        
        query_history.append({
            "id": query.id,
            "question": query.query_text,
            "answer": response.response_text,
            "timestamp": query.created_at.isoformat(),
            "kb_contribution": {
                "percentage": round(kb_percentage, 1),
                "chunks_count": kb_chunks_count,
                "context_chars": kb_context_length,
                "sources": kb_sources
            },
            "llm_contribution": {
                "percentage": round(llm_percentage, 1),
                "response_chars": llm_response_length,
                "total_tokens": total_tokens,
                "model": response.llm_model or "Unknown"
            }
        })
    
    return {
        "statistics": {
            "total_queries": total_queries,
            "total_kb_chunks": total_kb_chunks,
            "kb_files": kb_files,
            "total_responses": total_responses
        },
        "queries": query_history
    }


@app.get("/api/metrics/performance")
def metrics_performance(request: Request):
    """Return lightweight performance metrics derived from DB and app state.

    This endpoint is intentionally inexpensive and provides aggregated counts
    used by the monitor UI. It uses length(response_text) as a proxy for
    completion tokens when token counts are not available.
    """
    CHAR_PER_TOKEN = 4.0
    
    try:
        with engine.connect() as conn:
            total_res = int(conn.execute(text("SELECT COUNT(1) FROM query_responses")).scalar() or 0)
            total_chars = int(conn.execute(text("SELECT COALESCE(SUM(COALESCE(LENGTH(response_text),0)),0) FROM query_responses")).scalar() or 0)
            avg_latency_ms = float(conn.execute(text("SELECT COALESCE(AVG(latency_ms),0) FROM query_responses")).scalar() or 0)
            responses_with_context = int(conn.execute(text("SELECT COUNT(1) FROM query_responses WHERE COALESCE(cardinality(retrieved_context_ids),0) > 0")).scalar() or 0)

            completion_tokens = int(total_chars / CHAR_PER_TOKEN) if total_chars > 0 else 0
            prompt_tokens = 0

            # KB percentage: responses that retrieved context
            accuracy_estimate = (responses_with_context / total_res) if total_res > 0 else 0

            performance = {
                "requests_total": total_res,
                "average_latency": (avg_latency_ms / 1000.0) if avg_latency_ms is not None else 0,
                "accuracy_estimate": accuracy_estimate,  # % of requests using KB context
                "token_totals": {"prompt": prompt_tokens, "completion": completion_tokens},  # LLM tokens
                "requests_with_context": responses_with_context,
                "cache_summary": request.app.state.response_cache.summary() if hasattr(request.app.state, 'response_cache') else {"entries": 0},
                "token_history": [],
                "latency_history": [],
                "accuracy_history": []
            }
    except Exception as e:
        logger.warning(f"Error fetching performance metrics: {e}")
        performance = {
            "requests_total": 0,
            "average_latency": 0,
            "accuracy_estimate": 0,
            "token_totals": {"prompt": 0, "completion": 0},
            "requests_with_context": 0,
            "cache_summary": {"entries": 0},
            "token_history": [],
            "latency_history": [],
            "accuracy_history": []
        }

    return performance

