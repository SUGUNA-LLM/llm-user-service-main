"""
Main routes - home, health, diagnostics (FastAPI).
"""

from fastapi import APIRouter, Request
import logging
import platform
from datetime import datetime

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

