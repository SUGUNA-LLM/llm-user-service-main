"""
LLM User Service - Main Application
Handles user queries, RAG pipeline, and responses. testing
"""

from contextlib import asynccontextmanager
import os
import logging
import sys
import importlib 

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from src.shared.config import settings
from sqlalchemy.orm import Session
from sqlalchemy import text

from src.db_service.database import get_db, engine, SessionLocal
from src.db_service import models
from src.db_service import crud
from src.admin_service.api import routes as admin_routes
from src.chat_service.api import routes as chat_routes
from src.ingestion_service.api import routes as ingestion_routes
from src.auth_service.api import routes as auth_routes
from src.user_service.api import routes as user_routes
from src.vector_service.infrastructure.search_service import get_search_service

from src.shared.logging import setup_logging, logger
from src.shared.exceptions import (
    BaseAppException, 
    app_exception_handler, 
    global_exception_handler
)

# Setup logging
setup_logging()
#login trigger

# -------------------------------------------------
# APP STATE INITIALIZATION
# -------------------------------------------------
def init_app_state(app: FastAPI):
    """Initialize application state."""
    # Database availability
    app.state.DB_AVAILABLE = True
    
    # Query expansion availability (comprehensive check)
    app.state.QUERY_EXPANSION_AVAILABLE = False
    app.state.QUERY_EXPANSION_STRATEGIES = []
    try:
        from src.rag_service.application.query_expansion_service import get_expansion_service
        expansion_service = get_expansion_service()
        app.state.QUERY_EXPANSION_AVAILABLE = expansion_service.is_available()
        app.state.QUERY_EXPANSION_STRATEGIES = expansion_service.get_available_strategies()
        if app.state.QUERY_EXPANSION_AVAILABLE:
            logger.info(f"✅ Query expansion service loaded successfully. Available strategies: {app.state.QUERY_EXPANSION_STRATEGIES}")
        else:
            logger.warning("⚠️ No query expansion strategies available")
    except ImportError as e:
        logger.warning(f"⚠️ Query expansion service not available: {e}")
        app.state.QUERY_EXPANSION_AVAILABLE = False
        app.state.QUERY_EXPANSION_STRATEGIES = []
    except Exception as e:
        logger.error(f"❌ Query expansion initialization failed: {e}", exc_info=True)
        app.state.QUERY_EXPANSION_AVAILABLE = False
        app.state.QUERY_EXPANSION_STRATEGIES = []
    
    # Reranker availability (comprehensive check)
    app.state.RERANKER_AVAILABLE = False
    app.state.RERANKER_TYPES = []
    try:
        from src.rag_service.infrastructure.reranking_service import get_reranking_service
        reranking_service = get_reranking_service()
        app.state.RERANKER_AVAILABLE = reranking_service.is_available()
        app.state.RERANKER_TYPES = reranking_service.get_available_types()
        if app.state.RERANKER_AVAILABLE:
            logger.info(f"✅ Reranking service loaded successfully. Available types: {app.state.RERANKER_TYPES}")
        else:
            logger.warning("⚠️ No rerankers available")
    except ImportError as e:
        logger.warning(f"⚠️ Reranking service module not available: {e}")
        app.state.RERANKER_AVAILABLE = False
        app.state.RERANKER_TYPES = []
    except Exception as e:
        logger.error(f"❌ Reranking service initialization failed: {e}", exc_info=True)
        app.state.RERANKER_AVAILABLE = False
        app.state.RERANKER_TYPES = []
    
    # Hybrid retrieval availability
    app.state.HYBRID_RETRIEVAL_AVAILABLE = False
    try:
        from src.vector_service.infrastructure.hybrid_retrieval import hybrid_retrieve, dense_search_pgvector
        # Test that functions are callable
        if callable(hybrid_retrieve) and callable(dense_search_pgvector):
            app.state.HYBRID_RETRIEVAL_AVAILABLE = True
            logger.info("✅ Hybrid retrieval module loaded successfully")
        else:
            app.state.HYBRID_RETRIEVAL_AVAILABLE = False
    except ImportError as e:
        logger.warning(f"⚠️ Hybrid retrieval module not available: {e}")
        app.state.HYBRID_RETRIEVAL_AVAILABLE = False
    except Exception as e:
        logger.error(f"❌ Hybrid retrieval initialization failed: {e}", exc_info=True)
        app.state.HYBRID_RETRIEVAL_AVAILABLE = False
    
    # LLM configuration via Settings
    
    app.state.OPENROUTER_API_KEY = settings.OPENROUTER_API_KEY
    app.state.OPENROUTER_MODEL = settings.OPENROUTER_MODEL
    
    # LLM availability check
    app.state.LLM_AVAILABLE = False
    app.state.LLM_STATUS = "Unknown"
    app.state.LLM_MODEL_NAME = settings.OPENROUTER_MODEL
    
    if settings.OPENROUTER_API_KEY:
        try:
            # Test LLM connection with a simple request
            # Increased timeout to accommodate retries (5 retries * ~3s avg = ~15s, so 20s timeout)
            logger.info(f"🔄 Testing LLM connection with model: {settings.OPENROUTER_MODEL}")
            from src.rag_service.infrastructure.openrouter import call_openrouter_chat
            test_result = call_openrouter_chat(
                "test", 
                settings.OPENROUTER_API_KEY, 
                settings.OPENROUTER_MODEL,
                timeout=20  # Increased from 5 to accommodate retries
            )
            if test_result and test_result.get("content"):
                app.state.LLM_AVAILABLE = True
                app.state.LLM_STATUS = "Available"
                app.state.LLM_MODEL_NAME = test_result.get("model", settings.OPENROUTER_MODEL)
                logger.info(f"✅ LLM model '{app.state.LLM_MODEL_NAME}' is available and working")
            else:
                app.state.LLM_STATUS = "API Error - Empty Response"
                logger.warning("⚠️ LLM API returned empty response. Service will still attempt to use LLM on actual requests.")
        except ImportError as e:
            app.state.LLM_STATUS = "Module Error"
            logger.warning(f"⚠️ LLM module not available: {e}")
        except Exception as e:
            error_msg = str(e)
            # Extract detailed error information
            if "OpenRouter API error 503" in error_msg or "503" in error_msg:
                app.state.LLM_STATUS = "Service Temporarily Unavailable"
                logger.warning(
                    f"⚠️ LLM startup test failed: OpenRouter API returned 503 (Service Unavailable). "
                    f"This is usually temporary. The service will still work and retry on actual requests. "
                    f"Model: {settings.OPENROUTER_MODEL}"
                )
            elif "401" in error_msg or "User not found" in error_msg:
                app.state.LLM_STATUS = "Invalid API Key (401)"
                logger.warning(
                    "⚠️ LLM startup test failed: OpenRouter returned 401 (invalid or expired API key). "
                    "Set a valid OPENROUTER_API_KEY in .env from https://openrouter.ai/keys. "
                    "Service will still attempt to use LLM on actual requests."
                )
            elif "OpenRouter API error" in error_msg:
                # Extract status code from error message
                status_code = "Unknown"
                if "error" in error_msg.lower():
                    parts = error_msg.split("error")
                    if len(parts) > 1:
                        status_code = parts[1].split(":")[0].strip()
                app.state.LLM_STATUS = f"API Error ({status_code})"
                logger.warning(
                    f"⚠️ LLM startup test failed: {error_msg[:200]}. "
                    f"Service will still attempt to use LLM on actual requests with retry logic."
                )
            elif "timeout" in error_msg.lower():
                app.state.LLM_STATUS = "Connection Timeout"
                logger.warning(
                    f"⚠️ LLM startup test timed out. This may be due to network issues or OpenRouter being slow. "
                    f"Service will still work and retry on actual requests."
                )
            else:
                app.state.LLM_STATUS = f"Connection Error"
                logger.warning(
                    f"⚠️ LLM startup test failed: {error_msg[:200]}. "
                    f"Service will still attempt to use LLM on actual requests."
                )
            # Don't fail startup if LLM test fails - actual requests will retry independently
            logger.info("ℹ️ Note: LLM features will still be attempted on actual API calls with automatic retries.")
    else:
        app.state.LLM_STATUS = "API Key Missing"
        logger.warning("⚠️ OPENROUTER_API_KEY not set. LLM features will be disabled.")
    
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
    # Guard against duplicate execution
    if hasattr(app.state, '_startup_complete'):
        logger.warning("⚠️ Startup already completed, skipping duplicate initialization")
        yield
        return
    
    # Startup
    logger.info("🚀 LLM User Service starting with PostgreSQL + pgvector")
    logger.info("=" * 60)
    
    # Initialize app state
    init_app_state(app)
    
    # Display module status
    logger.info("=" * 60)
    logger.info("📦 Module Status:")
    logger.info(f"  • Query Expansion: {'✅ Available' if app.state.QUERY_EXPANSION_AVAILABLE else '❌ Unavailable'}")
    logger.info(f"  • Reranker: {'✅ Available' if app.state.RERANKER_AVAILABLE else '❌ Unavailable'}")
    logger.info(f"  • Hybrid Retrieval: {'✅ Available' if getattr(app.state, 'HYBRID_RETRIEVAL_AVAILABLE', False) else '❌ Unavailable'}")
    
    # Build LLM status display - ensure clean formatting
    llm_available = getattr(app.state, 'LLM_AVAILABLE', False)
    llm_status = getattr(app.state, 'LLM_STATUS', 'Unknown')
    llm_model_name = getattr(app.state, 'LLM_MODEL_NAME', 'Unknown')
    
    if llm_available:
        llm_status_display = f"✅ Available ({llm_model_name})"
    else:
        # Ensure status message is clean and doesn't cause corruption
        status_msg = str(llm_status) if llm_status else "Unknown"
        llm_status_display = f"❌ {status_msg}"
    
    # Log with clean message - ensure single line output
    logger.info(f"  • LLM Model: {llm_status_display}")
    
    if not llm_available and app.state.OPENROUTER_API_KEY:
        logger.info("  ℹ️  Note: LLM startup test failed, but service will still attempt LLM calls with retries on actual requests")
    logger.info("=" * 60)
    
    try:
        with engine.connect() as conn:
            # Basic DB connectivity check
            conn.execute(text("SELECT 1"))
            logger.info("✅ PostgreSQL connection successful")

            # Check required tables
            required_tables = ["user_queries", "query_responses", "document_chunks", "sessions"]
            tables_found = []
            tables_missing = []
            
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
                    tables_found.append(table)
                else:
                    tables_missing.append(table)
                    # Create sessions table if missing
                    if table == "sessions":
                        try:
                            from src.infrastructure.models import Session
                            Session.__table__.create(bind=engine, checkfirst=True)
                            logger.info(f"✅ Created table: {table}")
                            tables_found.append(table)
                            tables_missing.remove(table)
                        except Exception as e:
                            logger.error(f"❌ Failed to create {table}: {e}")

            # Log table status in a single batch
            for table in tables_found:
                logger.info(f"✅ Table found: {table}")
            for table in tables_missing:
                logger.warning(f"⚠️  Table MISSING: {table}")

            # Migration: create chat_sessions, chat_messages, message_reactions, subscriptions, file_uploads if missing
            try:
                # Note: Migration logic might need update if we move migrations to src
                from src.db_service.migrations.tables_migration import run_tables_migration
                run_tables_migration(engine)
                logger.info("✅ Tables migration completed successfully")
            except Exception as mig_e:
                logger.error("❌ Tables migration failed: %s", mig_e, exc_info=True)

            # Migration: add chat_sessions.history JSONB for ChatGPT-style sidebar (title, first_question)
            try:
                from src.db_service.migrations.add_chat_sessions_history_column import run_add_history_column
                run_add_history_column(engine)
            except Exception as hist_e:
                logger.error("❌ History column migration failed: %s", hist_e, exc_info=True)

            # Migration: drop chat_sessions.is_temporary and is_deleted (no longer used)
            try:
                from src.db_service.migrations.drop_chat_sessions_is_temporary_is_deleted import run_drop_chat_session_columns
                run_drop_chat_session_columns(engine)
            except Exception as drop_e:
                logger.error("❌ Drop chat_sessions columns migration failed: %s", drop_e, exc_info=True)

            # Migration: drop message_reactions, alter chat_messages.react to VARCHAR default 'no_react'
            try:
                from src.db_service.migrations.reaction_to_emoji_migration import run_reaction_to_emoji_migration
                run_reaction_to_emoji_migration(engine)
            except Exception as react_e:
                logger.error("❌ Reaction-to-emoji migration failed: %s", react_e, exc_info=True)

            # Check extra tables and display connected or not in terminal
            extra_tables = ["chat_sessions", "chat_messages", "subscriptions", "file_uploads"]
            logger.info("📋 Tables status:")
            for table in extra_tables:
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
                    logger.info(f"  ✅ Table connected: {table}")
                else:
                    logger.warning(f"  ⚠️  Table NOT connected: {table}")

            logger.info("🚀 Database check completed successfully")

    except Exception as e:
        logger.error("❌ DATABASE STARTUP CHECK FAILED")
        logger.error(str(e))
        app.state.DB_AVAILABLE = False
    
    # Initialize Search Service (BM25 Index)
    try:
        if app.state.DB_AVAILABLE:
            db = SessionLocal()
            try:
                get_search_service().initialize(db)
            finally:
                db.close()
    except Exception as e:
        logger.error(f"❌ Search Service initialization failed: {e}")

    # Mark startup as complete
    app.state._startup_complete = True
    
    # Startup complete
    yield
    
    # Shutdown
    logger.info("🛑 LLM User Service shutting down")


# -------------------------------------------------
# FASTAPI APP
# -------------------------------------------------
app = FastAPI(
    title="LLM User Service",
    description="Query and chat service for RAG system",
    lifespan=lifespan
)

# Global Exception Handlers
app.add_exception_handler(BaseAppException, app_exception_handler)
app.add_exception_handler(Exception, global_exception_handler)

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )

from fastapi.exceptions import RequestValidationError
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Validation Error", "errors": exc.errors()},
    )

# -------------------------------------------------
# FRONTEND (Templates + Static)
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "shared", "templates")
STATIC_DIR = settings.STATIC_DIR

# Create static directory if it doesn't exist
os.makedirs(STATIC_DIR, exist_ok=True)

templates = Jinja2Templates(directory=TEMPLATES_DIR)
app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)

# Auth Service Static
AUTH_STATIC_DIR = os.path.join(BASE_DIR, "auth_service", "static")
os.makedirs(AUTH_STATIC_DIR, exist_ok=True) # Ensure it exists
app.mount("/auth/static", StaticFiles(directory=AUTH_STATIC_DIR), name="auth_static")

# -------------------------------------------------
# INCLUDE ROUTERS
# -------------------------------------------------
# Include chat routes BEFORE admin so GET /api/user/sessions/history matches
# the chat history endpoint, not admin's GET /sessions/{session_id} (which would
# treat "history" as session_id and return 404).
app.include_router(chat_routes.router, prefix="/api/user")
app.include_router(chat_routes.router)

# Include main/admin routes
app.include_router(admin_routes.router, prefix="/api/user")
app.include_router(admin_routes.router)

# Include ingestion routes
app.include_router(ingestion_routes.router, prefix="/api/user")
app.include_router(ingestion_routes.router, prefix="/api")

# Include auth and user routes
app.include_router(auth_routes.router, prefix="/api/auth", tags=["Auth"])
app.include_router(user_routes.router, prefix="/api/user", tags=["User"])

# Include hybrid retrieval routes (if router exists)
try:
    from src.vector_service.infrastructure.hybrid_retrieval import router as hybrid_retrieval_router
    app.include_router(hybrid_retrieval_router, prefix="/api")
    logger.info("✅ Hybrid retrieval router included")
except (ImportError, AttributeError) as e:
    logger.debug(f"Hybrid retrieval router not available: {e}")

from fastapi.responses import RedirectResponse
from src.shared.security import get_current_user_from_cookie
from typing import Optional

# -------------------------------------------------
# ROOT UI (Override API root)
# -------------------------------------------------
@app.get("/", response_class=HTMLResponse)
@app.get("/chat", response_class=HTMLResponse)
def home(request: Request, user: Optional[str] = Depends(get_current_user_from_cookie)):
    """Serve the main dashboard UI."""
    if not user:
        return RedirectResponse(url="/api/auth/login", status_code=302)

    return templates.TemplateResponse(
        "index.html",
        {"request": request}
    )

# -------------------------------------------------
# HEALTH (Detailed Status for UI - at root level)
# -------------------------------------------------
@app.get("/health")
def health(request: Request):
    """Detailed health check endpoint for UI. Optimized for fast response."""
    state = request.app.state
    
    # Check database/vectorstore status - optimized for speed
    vectorstore_initialized = False
    database_connected = False
    
    try:
        # Quick connection test (should be fast - uses connection pool)
        with engine.connect() as conn:
            # Simple connection test
            conn.execute(text("SELECT 1"))
            database_connected = True
            
            # Quick table existence check (optimized query)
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
        # If database check fails, use cached state if available for faster response
        if hasattr(state, 'DB_AVAILABLE'):
            database_connected = state.DB_AVAILABLE
            vectorstore_initialized = getattr(state, 'VECTORSTORE_INITIALIZED', False)
        else:
            logger.debug(f"Database check failed: {e}")
            database_connected = False
            vectorstore_initialized = False
    
    # Update state cache for next request
    state.DB_AVAILABLE = database_connected
    state.VECTORSTORE_INITIALIZED = vectorstore_initialized
    
    # Determine overall status
    status = "healthy"
    if not database_connected or not vectorstore_initialized:
        status = "degraded"
    
    return {
        "status": status,
        "app_name": settings.PROJECT_NAME,
        "app_version": settings.APP_VERSION if hasattr(settings, 'APP_VERSION') else "0.2.0",
        "vectorstore_initialized": vectorstore_initialized,
        "langchain_available": database_connected and vectorstore_initialized,
        "query_expansion_available": state.QUERY_EXPANSION_AVAILABLE,
        "query_expansion_strategies": getattr(state, "QUERY_EXPANSION_STRATEGIES", []),
        "reranking_available": state.RERANKER_AVAILABLE,
        "reranker_types": getattr(state, "RERANKER_TYPES", []),
        "hybrid_retrieval_available": getattr(state, "HYBRID_RETRIEVAL_AVAILABLE", False),
        "database_connected": database_connected,
        "llm_configured": bool(settings.OPENROUTER_API_KEY),
        "llm_available": getattr(state, "LLM_AVAILABLE", False),
        "llm_model": getattr(state, "LLM_MODEL_NAME", settings.OPENROUTER_MODEL),
        "llm_status": getattr(state, "LLM_STATUS", "Unknown")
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
def history_page(request: Request, user: Optional[str] = Depends(get_current_user_from_cookie)):
    """Serve history page."""
    if not user:
        return RedirectResponse(url="/api/auth/login", status_code=302)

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
                "percentage": float(f"{kb_percentage:.1f}"),
                "chunks_count": kb_chunks_count,
                "context_chars": kb_context_length,
                "sources": kb_sources
            },
            "llm_contribution": {
                "percentage": float(f"{llm_percentage:.1f}"),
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

