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
from sqlalchemy import text, func, desc
from datetime import datetime, timedelta

from app.database import get_db, engine
from app import models, crud
from app.routes import main as main_routes
from app.routes import chat as chat_routes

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
    app.state.OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-3.5-turbo")
    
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
            required_tables = ["user_queries", "query_responses", "document_chunks"]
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
                    print(f"❌ Table MISSING: {table}")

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
app.include_router(main_routes.router, prefix="/api/user")
# Also include main routes under `/api` to support legacy frontend calls
app.include_router(main_routes.router, prefix="/api")
app.include_router(chat_routes.router)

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
def history_api(db: Session = Depends(get_db), limit: int = 100):
    """
    Get recent query history with KB and LLM contribution statistics.
    Returns queries with their answers and contribution breakdown.
    """
    try:
        # Get recent queries with their responses
        cutoff_time = datetime.utcnow() - timedelta(days=30)
        queries = (
            db.query(models.UserQuery)
            .filter(models.UserQuery.created_at >= cutoff_time)
            .order_by(desc(models.UserQuery.created_at))
            .limit(limit)
            .all()
        )
        
        result_queries = []
        
        for query in queries:
            # Get response for this query
            response = (
                db.query(models.QueryResponse)
                .filter(models.QueryResponse.query_id == query.id)
                .first()
            )
            
            # Get KB contribution (chunks used)
            kb_chunks_count = 0
            kb_context_chars = 0
            kb_sources = []
            
            if response and response.retrieved_context_ids:
                chunk_ids = response.retrieved_context_ids
                kb_chunks_count = len(chunk_ids)
                
                # Get chunks to calculate context length and sources
                chunks = (
                    db.query(models.DocumentChunk)
                    .filter(models.DocumentChunk.id.in_(chunk_ids))
                    .all()
                )
                
                for chunk in chunks:
                    if chunk.chunk_text:
                        kb_context_chars += len(chunk.chunk_text)
                    if chunk.source_name and chunk.source_name not in kb_sources:
                        kb_sources.append(chunk.source_name)
            
            # Get LLM contribution
            llm_response_chars = len(response.response_text) if response and response.response_text else 0
            llm_tokens = 0
            llm_model = response.llm_model if response else "Unknown"
            
            # Calculate total contribution
            total_chars = kb_context_chars + llm_response_chars
            kb_percentage = (kb_context_chars / total_chars * 100) if total_chars > 0 else 0
            llm_percentage = (llm_response_chars / total_chars * 100) if total_chars > 0 else 0
            
            # If no response, assume 100% LLM (fallback)
            if not response:
                kb_percentage = 0
                llm_percentage = 100
            
            result_queries.append({
                "id": query.id,
                "question": query.query_text,
                "answer": response.response_text if response and response.response_text else "No answer available",
                "timestamp": query.created_at.isoformat() if query.created_at else datetime.utcnow().isoformat(),
                "kb_contribution": {
                    "percentage": kb_percentage,
                    "chunks_count": kb_chunks_count,
                    "context_chars": kb_context_chars,
                    "sources": kb_sources[:10]  # Limit to 10 sources
                },
                "llm_contribution": {
                    "percentage": llm_percentage,
                    "response_chars": llm_response_chars,
                    "total_tokens": llm_tokens,
                    "model": llm_model
                }
            })
        
        # Get overall statistics
        total_queries = db.query(func.count(models.UserQuery.id)).scalar() or 0
        total_responses = db.query(func.count(models.QueryResponse.id)).scalar() or 0
        total_chunks = db.query(func.count(models.DocumentChunk.id)).scalar() or 0
        
        # Get distinct source files
        distinct_sources = (
            db.query(models.DocumentChunk.source_name)
            .filter(models.DocumentChunk.source_name.isnot(None))
            .distinct()
            .all()
        )
        kb_files_count = len([s[0] for s in distinct_sources if s[0]])
        
        return {
            "queries": result_queries,
            "statistics": {
                "total_queries": total_queries,
                "total_responses": total_responses,
                "total_kb_chunks": total_chunks,
                "kb_files": kb_files_count
            }
        }
    except Exception as e:
        logger.error(f"Error fetching history: {e}", exc_info=True)
        return {
            "queries": [],
            "statistics": {
                "total_queries": 0,
                "total_responses": 0,
                "total_kb_chunks": 0,
                "kb_files": 0
            },
            "error": str(e)
        }