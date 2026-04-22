"""
Web search status (configuration) for operators and UI.
"""

from fastapi import APIRouter

from src.shared.config import settings

router = APIRouter(tags=["web-search"])


@router.get("/web-search/status")
def web_search_status():
    """Whether tax web search is configured (Serper API key present)."""
    key = (settings.SERPER_API_KEY or "").strip()
    return {
        "enabled": bool(key),
        "provider": "serper",
    }
