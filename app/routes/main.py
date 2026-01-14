"""
Main routes - home, health, diagnostics (FastAPI).
"""

from fastapi import APIRouter, Request, Depends, Body
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Dict, List
import logging
import platform
import time
import requests
from datetime import datetime

from app.database import get_db
from app import models, crud, schemas
from app.services.monitoring import monitoring

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Main"])


@router.get("/info")
def api_info():
    """
    API info endpoint.
    """
    return {
        "service": "LLM User Service",
        "status": "running",
        "description": "Query and chat service for RAG system"
    }


@router.get("/health")
def health(request: Request):
    """
    Health check endpoint.
    """
    state = request.app.state

    status = "healthy"

    if not state.DB_AVAILABLE:
        status = "degraded"

    return {
        "status": status,
        "database_connected": state.DB_AVAILABLE,
        "query_expansion_available": state.QUERY_EXPANSION_AVAILABLE,
        "reranking_available": state.RERANKER_AVAILABLE,
        "llm_configured": bool(state.OPENROUTER_API_KEY),
    }
@router.get("/storage-status")
def storage_status():
    return {
        "usage_percent": 0,
        "total_size_gb": 0,
        "max_storage_size_gb": 130,
        "available_space_gb": 130,
        "file_count": 0,
        "warning": False,
        "critical": False
    }


@router.get("/.well-known/appspecific/com.chrome.devtools.json")
def chrome_devtools_manifest():
    """Return a minimal Chrome DevTools app-specific manifest to satisfy devtools requests."""
    return {
        "name": "LLM User Service",
        "description": "DevTools app manifest",
        "manifest_version": 1
    }


@router.get("/upload-limits")
def upload_limits():
    """Return upload limits used by the UI."""
    return {
        "max_files_per_request": 100,
        "max_content_length_mb": 1024,
        "allowed_types": [".pdf", ".txt", ".docx", ".csv", ".xlsx"]
    }

@router.get("/diagnostics")
def diagnostics(request: Request):
    """
    Diagnostics endpoint for debugging.
    """
    state = request.app.state

    diag = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "system": {
            "platform": platform.system(),
            "platform_release": platform.release(),
            "python_version": platform.python_version(),
            "machine": platform.machine(),
        },
        "components": {
            "database": {
                "connected": state.DB_AVAILABLE,
                "type": "PostgreSQL (pgvector)",
            },
            "reranker": {
                "available": state.RERANKER_AVAILABLE,
            },
            "query_expansion": {
                "available": state.QUERY_EXPANSION_AVAILABLE,
            },
            "llm": {
                "provider": "OpenRouter",
                "model": state.OPENROUTER_MODEL,
            },
        },
        "cache": state.response_cache.summary()
        if hasattr(state, "response_cache") else {},
    }

    return diag


@router.get("/monitoring/metrics")
def get_monitoring_metrics():
    """Get all monitoring metrics."""
    return monitoring.get_metrics()


@router.get("/monitoring/memory")
def get_memory_from_db(db: Session = Depends(get_db)):
    """Get memory (queries and answers) from database - persists across server restarts."""
    from sqlalchemy import desc
    from datetime import datetime, timedelta
    
    try:
        # Get recent queries with their responses (last 24 hours, limit 100)
        cutoff_time = datetime.utcnow() - timedelta(hours=24)
        
        queries = (
            db.query(models.UserQuery)
            .filter(models.UserQuery.created_at >= cutoff_time)
            .order_by(desc(models.UserQuery.created_at))
            .limit(100)
            .all()
        )
        
        memory_items = []
        for query in queries:
            # Get response for this query
            response = (
                db.query(models.QueryResponse)
                .filter(models.QueryResponse.query_id == query.id)
                .first()
            )
            
            if response:
                # Get token info from response metadata
                response_metadata = response.response_metadata or {}
                prompt_tokens = response_metadata.get("prompt_tokens", 0) or 0
                completion_tokens = response_metadata.get("completion_tokens", 0) or 0
                source_names = response_metadata.get("source_names", []) or []
                
                # Ensure session_id is always present - use query session_id or generate one
                session_id = query.session_id
                if not session_id or session_id.strip() == "":
                    # Generate a session ID from query timestamp if missing
                    import uuid
                    date_str = query.created_at.strftime("%d%m%Y")
                    short_uuid = str(uuid.uuid4())[:8]
                    session_id = f"{date_str}-{short_uuid}"
                
                memory_items.append({
                    "timestamp": query.created_at.isoformat(),
                    "query": query.query_text or "",
                    "response": response.response_text or "",
                    "session_id": session_id,
                    "llm_model": response.llm_model or "Unknown",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "source_names": source_names
                })
        
        return memory_items
    except Exception as e:
        logger.error(f"Error loading memory from database: {e}", exc_info=True)
        # Return in-memory memory as fallback
        return list(monitoring.memory)


@router.get("/monitoring/resources")
def get_resources_info(db: Session = Depends(get_db)):
    """Get information about knowledge base resources."""
    # Query the database for actual counts
    total_chunks = db.query(models.DocumentChunk).count()
    
    # Count files and types
    file_counts = db.query(
        models.DocumentChunk.file_type,
        func.count(func.distinct(models.DocumentChunk.file_path))
    ).group_by(models.DocumentChunk.file_type).all()
    
    file_types = {ftype: count for ftype, count in file_counts}
    total_files = sum(file_types.values())
    
    # Get KB source names and chunk counts
    kb_source_counts = db.query(
        models.DocumentChunk.source_name,
        func.count(models.DocumentChunk.id)
    ).group_by(models.DocumentChunk.source_name).all()
    
    kb_source_names = {source: count for source, count in kb_source_counts}
    
    monitoring.update_resources(
        total_chunks=total_chunks,
        total_files=total_files,
        file_types=file_types,
        kb_source_names=kb_source_names
    )
    return monitoring.resources.copy()


@router.post("/monitoring/rag-settings")
def update_rag_settings(settings: Dict = Body(...)):
    """Update RAG settings."""
    monitoring.update_rag_settings(**settings)
    return {"status": "updated", "settings": monitoring.rag_settings.copy()}


@router.post("/monitoring/model-settings")
def update_model_settings(settings: Dict = Body(...)):
    """Update model settings."""
    monitoring.update_model_settings(**settings)
    return {"status": "updated", "settings": monitoring.model_settings.copy()}


@router.get("/monitoring/response-log")
def get_response_log(db: Session = Depends(get_db), limit: int = 20):
    """Get recent query responses from the database."""
    from sqlalchemy import desc
    from datetime import datetime, timedelta
    
    cutoff_time = datetime.utcnow() - timedelta(hours=24)
    responses = (
        db.query(models.QueryResponse)
        .filter(models.QueryResponse.created_at >= cutoff_time)
        .order_by(desc(models.QueryResponse.created_at))
        .limit(limit)
        .all()
    )
    
    return [
        {
            "id": r.id,
            "query_id": r.query_id,
            "response_text": r.response_text,
            "llm_model": r.llm_model,
            "latency_ms": r.latency_ms,
            "created_at": r.created_at.isoformat(),
            "prompt_tokens": r.response_metadata.get("prompt_tokens") if r.response_metadata else None,
            "completion_tokens": r.response_metadata.get("completion_tokens") if r.response_metadata else None,
            "total_tokens": r.response_metadata.get("total_tokens") if r.response_metadata else None
        }
        for r in responses
    ]


@router.post("/api/session/track", response_model=schemas.SessionOut)
def track_session_endpoint(data: schemas.SessionIn, db: Session = Depends(get_db)):
    """Track a session and update its activity."""
    from app.services.session_service import track_session as track_session_service
    
    s = track_session_service(db, data.session_id)
    return {
        "session_id": s.session_id,
        "created_at": s.created_at.strftime("%d/%m/%Y %I:%M:%S %p"),
        "last_activity_at": s.last_activity_at.strftime("%d/%m/%Y %I:%M:%S %p"),
        "query_count": s.query_count
    }


@router.get("/api/session/list")
def list_sessions(db: Session = Depends(get_db)):
    """List all sessions ordered by last activity."""
    sessions = (
        db.query(models.Session)
        .order_by(models.Session.last_activity_at.desc())
        .all()
    )
    
    return [
        {
            "session_id": s.session_id,
            "created_at": s.created_at.strftime("%d/%m/%Y %I:%M:%S %p"),
            "last_activity_at": s.last_activity_at.strftime("%d/%m/%Y %I:%M:%S %p"),
            "query_count": s.query_count
        }
        for s in sessions
    ]


@router.get("/monitoring/sessions")
def get_sessions_info(db: Session = Depends(get_db)):
    """Get session information with accurate query counts from database."""
    from sqlalchemy import desc, inspect
    from datetime import datetime, timedelta
    
    # Check if sessions table exists
    inspector = inspect(db.bind)
    table_exists = "sessions" in inspector.get_table_names()
    
    if not table_exists:
        # Create table if it doesn't exist
        try:
            from app.models import Session
            Session.__table__.create(bind=db.bind, checkfirst=True)
        except Exception as e:
            logger.warning(f"Could not create sessions table: {e}")
            # Return empty dict if table creation fails
            return {}
    
    # Get sessions from database
    cutoff_time = datetime.utcnow() - timedelta(hours=24)
    try:
        sessions = (
            db.query(models.Session)
            .filter(models.Session.last_activity_at >= cutoff_time)
            .order_by(desc(models.Session.last_activity_at))
            .all()
        )
    except Exception as e:
        logger.warning(f"Error querying sessions table: {e}")
        # Return empty dict on error
        return {}
    
    # Convert to dictionary format - ensure query_count is properly read
    sessions_dict = {}
    for s in sessions:
        # Get query_count directly from database (no refresh needed as we just queried)
        query_count = int(s.query_count) if s.query_count is not None else 0
        sessions_dict[s.session_id] = {
            "created_at": s.created_at.isoformat(),
            "last_activity": s.last_activity_at.isoformat(),
            "last_activity_at": s.last_activity_at.isoformat(),
            "query_count": query_count
        }
    
    # Merge with in-memory active sessions for backward compatibility
    in_memory_sessions = monitoring.active_sessions.copy()
    for session_id, session_data in in_memory_sessions.items():
        if session_id not in sessions_dict:
            sessions_dict[session_id] = session_data
    
    return sessions_dict


@router.get("/endpoints-status")
def get_endpoints_status(request: Request):
    """Get status of all API endpoints for User Service, Cleaning Service, and Ingestion Service."""
    import os
    
    base_url = str(request.base_url).rstrip('/')
    app = request.app
    
    # Get service URLs from environment or use defaults
    cleaning_service_url = os.getenv("CLEANING_SERVICE_URL", "http://localhost:5000")
    ingestion_service_url = os.getenv("INGESTION_SERVICE_URL", "http://localhost:8000")
    
    # User Service endpoints
    user_service_endpoints = [
        {"name": "Info", "path": "/api/info", "method": "GET", "service": "user"},
        {"name": "Health", "path": "/api/health", "method": "GET", "service": "user"},
        {"name": "Diagnostics", "path": "/api/diagnostics", "method": "GET", "service": "user"},
        {"name": "Storage Status", "path": "/api/storage-status", "method": "GET", "service": "user"},
        {"name": "Upload Limits", "path": "/api/upload-limits", "method": "GET", "service": "user"},
        {"name": "Monitoring Metrics", "path": "/api/monitoring/metrics", "method": "GET", "service": "user"},
        {"name": "Monitoring Resources", "path": "/api/monitoring/resources", "method": "GET", "service": "user"},
        {"name": "Monitoring Response Log", "path": "/api/monitoring/response-log", "method": "GET", "service": "user"},
        {"name": "Chat", "path": "/chat", "method": "POST", "service": "user"},
        {"name": "Query", "path": "/query", "method": "POST", "service": "user"},
    ]
    
    # Cleaning Service endpoints
    cleaning_service_endpoints = [
        {"name": "Health", "path": "/health", "method": "GET", "service": "cleaning"},
        {"name": "Info", "path": "/api/info", "method": "GET", "service": "cleaning"},
        {"name": "Status", "path": "/api/status", "method": "GET", "service": "cleaning"},
        {"name": "Process", "path": "/api/process", "method": "POST", "service": "cleaning"},
    ]
    
    # Ingestion Service endpoints
    ingestion_service_endpoints = [
        {"name": "Health", "path": "/api/health", "method": "GET", "service": "ingestion"},
        {"name": "Info", "path": "/api/info", "method": "GET", "service": "ingestion"},
        {"name": "Diagnostics", "path": "/api/diagnostics", "method": "GET", "service": "ingestion"},
        {"name": "Upload CSV", "path": "/upload/csv", "method": "POST", "service": "ingestion"},
        {"name": "Ingest CSV", "path": "/admin/ingest-csv", "method": "POST", "service": "ingestion"},
        {"name": "Ingested Sources", "path": "/admin/ingested-sources", "method": "GET", "service": "ingestion"},
    ]
    
    endpoints = user_service_endpoints + cleaning_service_endpoints + ingestion_service_endpoints
    
    results = []
    
    # Check if routes exist in the app
    app_routes = {}
    for route in app.routes:
        if hasattr(route, 'path') and hasattr(route, 'methods'):
            for method in route.methods:
                if method != 'HEAD':  # Skip HEAD method
                    key = f"{method}:{route.path}"
                    app_routes[key] = route.path
    
    for endpoint in endpoints:
        status = "unknown"
        response_time_ms = None
        error = None
        service = endpoint.get("service", "user")
        
        try:
            # Determine which service URL to use
            if service == "cleaning":
                service_base_url = cleaning_service_url
            elif service == "ingestion":
                service_base_url = ingestion_service_url
            else:  # user service
                service_base_url = base_url
            
            # For user service, check if route exists in FastAPI app
            if service == "user":
                route_key = f"{endpoint['method']}:{endpoint['path']}"
                route_exists = route_key in app_routes
                
                if not route_exists:
                    # Try alternative paths
                    alt_paths = [
                        endpoint['path'].replace('/api/', '/api/user/'),
                        endpoint['path'].replace('/api/user/', '/api/'),
                    ]
                    for alt_path in alt_paths:
                        alt_key = f"{endpoint['method']}:{alt_path}"
                        if alt_key in app_routes:
                            route_exists = True
                            break
                
                if endpoint['method'] == 'GET' and route_exists:
                    # For GET requests, try to fetch
                    start_time = time.time()
                    try:
                        url = f"{service_base_url}{endpoint['path']}"
                        resp = requests.get(url, timeout=3, allow_redirects=True)
                        response_time_ms = int((time.time() - start_time) * 1000)
                        if resp.status_code == 200:
                            status = "online"
                        elif resp.status_code < 500:
                            status = "degraded"
                            error = f"HTTP {resp.status_code}"
                        else:
                            status = "error"
                            error = f"HTTP {resp.status_code}"
                    except requests.exceptions.Timeout:
                        status = "timeout"
                        error = "Request timeout"
                    except requests.exceptions.ConnectionError:
                        status = "offline"
                        error = "Connection error"
                    except Exception as e:
                        status = "error"
                        error = str(e)[:50]
                elif route_exists:
                    # For POST requests, mark as available if route exists
                    status = "available"
                    response_time_ms = 0
                else:
                    status = "offline"
                    error = "Route not found"
            else:
                # For Cleaning and Ingestion services, make HTTP requests
                if endpoint['method'] == 'GET':
                    start_time = time.time()
                    try:
                        url = f"{service_base_url}{endpoint['path']}"
                        resp = requests.get(url, timeout=3, allow_redirects=True)
                        response_time_ms = int((time.time() - start_time) * 1000)
                        if resp.status_code == 200:
                            status = "online"
                        elif resp.status_code < 500:
                            status = "degraded"
                            error = f"HTTP {resp.status_code}"
                        else:
                            status = "error"
                            error = f"HTTP {resp.status_code}"
                    except requests.exceptions.Timeout:
                        status = "timeout"
                        error = "Request timeout"
                    except requests.exceptions.ConnectionError:
                        status = "offline"
                        error = "Connection error"
                    except Exception as e:
                        status = "error"
                        error = str(e)[:50]
                else:  # POST
                    # For POST endpoints, try to check if service is reachable via health endpoint
                    try:
                        health_url = f"{service_base_url}/health" if service == "cleaning" else f"{service_base_url}/api/health"
                        health_resp = requests.get(health_url, timeout=2, allow_redirects=True)
                        if health_resp.status_code == 200:
                            status = "available"
                            response_time_ms = 0
                        else:
                            status = "degraded"
                            error = f"Service reachable but health check failed"
                    except:
                        status = "offline"
                        error = "Service unreachable"
        
        except Exception as e:
            status = "error"
            error = str(e)[:50]
            logger.warning(f"Error checking endpoint {endpoint['name']} ({service}): {e}")
        
        results.append({
            "name": endpoint["name"],
            "path": endpoint["path"],
            "method": endpoint["method"],
            "status": status,
            "response_time_ms": response_time_ms,
            "error": error,
            "service": service,
            "running": status in ["online", "available"]
        })
    
    # Calculate overall status per service
    user_endpoints = [r for r in results if r.get("service") == "user"]
    cleaning_endpoints = [r for r in results if r.get("service") == "cleaning"]
    ingestion_endpoints = [r for r in results if r.get("service") == "ingestion"]
    
    def calculate_service_status(service_results):
        online_count = sum(1 for r in service_results if r["status"] in ["online", "available"])
        total_count = len(service_results)
        if total_count == 0:
            return "unknown", 0, 0
        overall_status = "healthy" if online_count == total_count else "degraded" if online_count > 0 else "offline"
        return overall_status, online_count, total_count
    
    user_status, user_online, user_total = calculate_service_status(user_endpoints)
    cleaning_status, cleaning_online, cleaning_total = calculate_service_status(cleaning_endpoints)
    ingestion_status, ingestion_online, ingestion_total = calculate_service_status(ingestion_endpoints)
    
    # Overall status across all services
    total_online = user_online + cleaning_online + ingestion_online
    total_count = user_total + cleaning_total + ingestion_total
    overall_status = "healthy" if total_online == total_count else "degraded" if total_online > 0 else "offline"
    
    return {
        "overall_status": overall_status,
        "online_count": total_online,
        "total_count": total_count,
        "services": {
            "user": {
                "status": user_status,
                "online_count": user_online,
                "total_count": user_total,
                "endpoints": user_endpoints
            },
            "cleaning": {
                "status": cleaning_status,
                "online_count": cleaning_online,
                "total_count": cleaning_total,
                "endpoints": cleaning_endpoints
            },
            "ingestion": {
                "status": ingestion_status,
                "online_count": ingestion_online,
                "total_count": ingestion_total,
                "endpoints": ingestion_endpoints
            }
        },
        "endpoints": results,  # Keep for backward compatibility
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }

