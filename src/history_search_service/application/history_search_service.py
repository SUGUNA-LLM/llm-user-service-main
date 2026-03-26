"""
History search service: sidebar search.
All search logic lives here; router in api/routes.py calls this only.
"""
from typing import List, Any
import re

from sqlalchemy import desc, or_, String, select
from sqlalchemy.orm import Session

from src.db_service import models


def highlight_text(text: str, keyword: str) -> str:
    """Wrap matching keyword in <span class="highlight"> tags (case-insensitive)."""
    if not keyword or not (keyword or "").strip() or not text:
        return text
    pattern = re.compile(re.escape(keyword.strip()), re.IGNORECASE)
    return pattern.sub(lambda m: f"<span class=\"highlight\">{m.group(0)}</span>", text)


def search_sessions_history_suggestions(
    db: Session,
    user_id: str,
    search_term: str,
    *,
    limit: int = 10,
    history_days: int = -1,
    categories_allowed: Any = "all",
) -> List[dict]:
    """
    Search chat history by session title (history JSON) or user_queries.query_text.
    Returns list of {session_id, title, preview, title_highlight, preview_highlight}
    ordered by session updated_at DESC, with plan-based retention + category gating.
    """
    if not (search_term or "").strip():
        return []
    pattern = f"%{(search_term or '').strip()}%"

    # Sessions whose title (in history JSON) matches
    title_match = models.ChatSession.history["title"].cast(String).ilike(pattern)
    # Session IDs that have at least one query matching the search term
    subq = (
        db.query(models.UserQuery.session_id)
        .filter(
            models.UserQuery.user_id == user_id,
            models.UserQuery.session_id.isnot(None),
            models.UserQuery.query_text.ilike(pattern),
        )
        .distinct()
        .subquery()
    )
    q = (
        db.query(models.ChatSession)
        .filter(
            models.ChatSession.user_id == user_id,
            or_(title_match, models.ChatSession.session_id.in_(select(subq.c.session_id))),
        )
    )

    # Plan retention cutoff (enterprise = -1 -> no cutoff)
    try:
        hd = int(history_days)
    except Exception:
        hd = -1
    if hd != -1:
        from datetime import datetime, timedelta

        cutoff = datetime.utcnow() - timedelta(days=max(0, hd))
        q = q.filter(models.ChatSession.created_at >= cutoff)

    # Fetch more than limit so post-filtering (category gating) still returns enough
    prelimit = min(200, max(limit * 5, limit))
    sessions = q.order_by(desc(models.ChatSession.updated_at)).limit(prelimit).all()
    if not sessions:
        return []

    session_ids = [s.session_id for s in sessions]
    # Latest query text per session for preview
    latest_queries = (
        db.query(models.UserQuery.session_id, models.UserQuery.query_text)
        .filter(models.UserQuery.session_id.in_(session_ids))
        .order_by(desc(models.UserQuery.created_at))
        .all()
    )
    preview_map = {}
    for sid, qtext in latest_queries:
        if sid not in preview_map:
            preview_map[sid] = (qtext or "")[:120].strip()

    def _title(sess: models.ChatSession) -> str:
        h = sess.history if isinstance(sess.history, dict) else {}
        return (h.get("title") or h.get("first_question") or "New chat") or "New chat"

    # Category gating:
    # chat_sessions has no category column; use dominant session badge as the session's category.
    allowed = categories_allowed
    enforce_cat = allowed != "all"
    allowed_set = set([str(x).upper() for x in (allowed or [])]) if enforce_cat else set()

    try:
        from src.chat_service.application.session_badge_service import calculate_session_badge
    except Exception:
        calculate_session_badge = None

    out: list[dict] = []
    for s in sessions:
        title = _title(s)
        preview = preview_map.get(s.session_id, "")

        if enforce_cat:
            cat = None
            if calculate_session_badge:
                try:
                    cat = str(calculate_session_badge(db, s.session_id) or "").upper()
                except Exception:
                    cat = None
            if not cat:
                cat = "GENERAL"
            if cat not in allowed_set:
                continue

        out.append(
            {
                "session_id": s.session_id,
                "title": title,
                "preview": preview,
                "title_highlight": highlight_text(title, search_term),
                "preview_highlight": highlight_text(preview, search_term) if preview else preview,
            }
        )
        if len(out) >= limit:
            break

    return out
