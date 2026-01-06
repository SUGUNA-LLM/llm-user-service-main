"""
Main routes - home, health, diagnostics (FastAPI).
"""

from fastapi import APIRouter, Request, Depends, Body
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import Dict, List
import logging
import platform
from datetime import datetime

from app.database import get_db
from app import models, crud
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

