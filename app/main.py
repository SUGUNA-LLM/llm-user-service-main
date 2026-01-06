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
# Include main routes under both the new service prefix and the original /api prefix
app.include_router(main_routes.router, prefix="/api/user")
app.include_router(main_routes.router, prefix="/api")

# Include chat/query routes under both new service prefix and original root paths
app.include_router(chat_routes.router, prefix="/api/user")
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
    """Get recent query history (API endpoint)."""
    queries = crud.get_recent_queries(db)
    return [
        {
            "id": q.id,
            "query_text": q.query_text,
            "created_at": q.created_at.isoformat(),
            "language": q.language
        }
        for q in queries
    ]

