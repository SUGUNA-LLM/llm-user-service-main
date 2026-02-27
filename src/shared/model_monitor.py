"""
Background model health monitor for OpenRouter LLM.
Runs a daily ping to the configured model and exposes status for /model-status and app.state.
"""

import logging
from datetime import datetime
from typing import Any, Dict, Optional

import requests
from apscheduler.schedulers.background import BackgroundScheduler

from src.shared.config import get_settings

logger = logging.getLogger(__name__)

# Status exposed to API and UI: ACTIVE, INACTIVE, UNKNOWN
model_status: Dict[str, Any] = {"status": "UNKNOWN", "last_checked": None, "model": None}

_scheduler: Optional[BackgroundScheduler] = None
_app_ref: Any = None


def check_model(app=None) -> None:
    """Ping OpenRouter chat completions for the configured model; update model_status and app.state."""
    global model_status
    settings = get_settings()
    api_key = settings.OPENROUTER_API_KEY
    model_name = settings.OPENROUTER_MODEL

    if not api_key:
        model_status["status"] = "INACTIVE"
        model_status["last_checked"] = datetime.now()
        model_status["model"] = model_name
        if app and hasattr(app, "state"):
            app.state.LLM_AVAILABLE = False
            app.state.LLM_STATUS = "API Key Missing"
        return

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 5,
            },
            timeout=10,
        )
        if response.status_code == 200:
            model_status["status"] = "ACTIVE"
            if app and hasattr(app, "state"):
                app.state.LLM_AVAILABLE = True
                app.state.LLM_STATUS = "Available"
        else:
            model_status["status"] = "INACTIVE"
            if app and hasattr(app, "state"):
                app.state.LLM_AVAILABLE = False
                app.state.LLM_STATUS = f"HTTP {response.status_code}"
    except Exception as e:
        logger.warning("Model monitor check failed: %s", e)
        model_status["status"] = "INACTIVE"
        if app and hasattr(app, "state"):
            app.state.LLM_AVAILABLE = False
            app.state.LLM_STATUS = "Connection Error"

    model_status["last_checked"] = datetime.now()
    model_status["model"] = model_name


def get_model_status() -> Dict[str, Any]:
    """Return current model status for the /model-status endpoint (last_checked as ISO string)."""
    out = {
        "status": model_status["status"],
        "model": model_status.get("model"),
    }
    last = model_status.get("last_checked")
    out["last_checked"] = last.isoformat() if last else None
    return out


def start_scheduler(app) -> None:
    """Start the background scheduler and run an initial check. Updates app.state on each run."""
    global _scheduler, _app_ref
    if _scheduler is not None:
        logger.warning("Model monitor scheduler already running")
        return
    _app_ref = app
    _scheduler = BackgroundScheduler()
    _scheduler.add_job(
        lambda: check_model(_app_ref),
        "interval",
        hours=24,
        id="model_health_check",
    )
    _scheduler.start()
    # Run once immediately so status and app.state are set
    check_model(_app_ref)
    logger.info("Model monitor scheduler started (daily OpenRouter health check)")


def shutdown_scheduler() -> None:
    """Stop the background scheduler on app shutdown."""
    global _scheduler, _app_ref
    if _scheduler is not None:
        try:
            _scheduler.shutdown(wait=False)
        except Exception as e:
            logger.warning("Model monitor scheduler shutdown: %s", e)
        _scheduler = None
        _app_ref = None
        logger.info("Model monitor scheduler stopped")
