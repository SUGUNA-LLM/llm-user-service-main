import logging
from typing import Optional, List

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session
from sqlalchemy import text

from src.db_service.database import get_db
from src.db_service import crud, models
from src.shared.security import get_current_user_email
from src.shared import schemas
from src.category_service.application.category_service import normalize_category
from src.subscription_service.constants import TIER_CONFIG

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Category"])


@router.get("/categories")
def get_category_counts(
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return question counts per category for the current user.

    Response shape (UI expects):
      [{ "id": "GST", "name": "GST", "question_count": 12 }, ...]
    """
    if not current_user_id:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )

    # Count only this user's questions; exclude temporary queries.
    rows = (
        db.query(
            func.coalesce(func.nullif(func.upper(func.trim(models.UserQuery.category)), ""), "GENERAL").label("cat"),
            func.count(models.UserQuery.id).label("cnt"),
        )
        .filter(
            models.UserQuery.user_id == current_user_id,
            models.UserQuery.is_temporary.is_(False),
        )
        .group_by("cat")
        .all()
    )

    counts = {normalize_category(r[0]): int(r[1] or 0) for r in rows}

    # Always return consistent set for UI (so badges don't disappear)
    ordered = ["GST", "INCOME_TAX", "TDS", "ROC", "GENERAL"]
    name_map = {
        "GST": "GST",
        "INCOME_TAX": "Income Tax",
        "TDS": "TDS",
        "ROC": "ROC",
        "GENERAL": "General",
    }
    out = []
    for cid in ordered:
        out.append(
            {
                "id": cid,
                "name": name_map.get(cid, cid),
                "question_count": int(counts.get(cid, 0)),
            }
        )
    return out


@router.get("/queries/category/{category}", response_model=List[schemas.QueryOut])
def get_queries_by_category(
    category: str,
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Filter user queries by detected category for the current user.
    This powers UI filtering (ChatGPT-style topic buckets) without new tables.
    """
    if not current_user_id:
        # Keep consistent with existing auth-gated history endpoints
        from fastapi import HTTPException

        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )

    normalized = normalize_category(category)

    # Plan-based category gating for history browsing (Free cannot open TDS/ROC).
    # Uses users.subscription -> TIER_CONFIG.categories_allowed.
    try:
        row = db.execute(
            text("SELECT subscription FROM users WHERE email = :email LIMIT 1"),
            {"email": current_user_id},
        ).mappings().first()
        plan = str((row or {}).get("subscription") or "free").strip().lower()
    except Exception:
        plan = "free"
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])
    allowed = cfg.get("categories_allowed", "all")
    if allowed != "all":
        allowed_set = {str(x).upper() for x in (allowed or [])}
        if normalized not in allowed_set and normalized != "GENERAL":
            from fastapi import HTTPException

            raise HTTPException(
                status_code=403,
                detail={
                    "error": "category_blocked",
                    "message": "Pro plan required to access this category.",
                    "detail": {"category": normalized, "blocked_categories": [normalized], "upgrade": "/pricing"},
                },
            )
    return crud.get_queries_by_user_and_category(db, current_user_id, normalized, limit=limit)

