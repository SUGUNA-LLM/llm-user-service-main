"""
Chat and Query routes - RAG pipeline endpoints.
Refactored to use ChatService (Controller Pattern).
"""
import logging
import uuid
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import text, func
from sentence_transformers import SentenceTransformer
from typing import Optional

from src.db_service.database import get_db
from src.db_service import crud, models
from src.shared import schemas
from src.shared.security import get_current_user_email
from src.chat_service.application.chat_service import ChatService
from src.subscription_service.application.minute_rate_limit_service import (
    enforce_chat_minute_limits,
    finalize_chat_minute_limits,
)
from src.subscription_service.constants import TIER_CONFIG

logger = logging.getLogger("fintax")

router = APIRouter(tags=["Chat"])
# -----------------------------------------------------------------------------
# Limit enforcement helpers (sync Session, enforced BEFORE RAG/LLM)
# -----------------------------------------------------------------------------


def _track_usage_atomic(db: Session, *, email: str, tokens_used: int, prompt_tokens: int, completion_tokens: int) -> None:
    """
    Increment monthly token counters for a user (best-effort). Daily request counters are not used.
    Used by chat and edit endpoints (enterprise edits may skip calling this).
    """
    if not email:
        return
    try:
        db.execute(
            text(
                """
                UPDATE users
                SET token_used_month = token_used_month + :tokens_used
                WHERE email = :email
                """
            ),
            {"email": email, "tokens_used": int(tokens_used or 0)},
        )
        db.commit()

        try:
            db.execute(
                text(
                    """
                    INSERT INTO token_usage (user_id, date, requests, tokens_in, tokens_out, cost_paise)
                    VALUES (:user_email, CURRENT_DATE, 1, :tokens_in, :tokens_out, 0)
                    ON CONFLICT (user_id, date) DO UPDATE SET
                      requests   = token_usage.requests + 1,
                      tokens_in  = token_usage.tokens_in + EXCLUDED.tokens_in,
                      tokens_out = token_usage.tokens_out + EXCLUDED.tokens_out
                    """
                ),
                {"user_email": email, "tokens_in": int(prompt_tokens or 0), "tokens_out": int(completion_tokens or 0)},
            )
            db.commit()
        except Exception as ledger_e:
            db.rollback()
            logger.warning("Token usage ledger upsert failed: %s", ledger_e, exc_info=True)
    except Exception as track_e:
        db.rollback()
        logger.warning("Subscription usage tracking failed: %s", track_e, exc_info=True)


def _ensure_resets_and_fetch_usage(db: Session, email: str) -> dict:
    """Apply monthly resets (next-request behavior) and return user usage row.

    Returns dict with keys: id, subscription, token_used_month, token_reset_at
    """
    row = db.execute(
        text(
            """
            SELECT
              id,
              subscription,
              COALESCE(token_used_month, 0) AS token_used_month,
              COALESCE(token_reset_at, date_trunc('month', NOW())::date) AS token_reset_at
            FROM users
            WHERE email = :email
            LIMIT 1
            """
        ),
        {"email": email},
    ).mappings().first()
    if not row:
        raise HTTPException(status_code=401, detail="Authenticated user not found.")

    user_id = int(row["id"])
    today = date.today()
    month_start = date(today.year, today.month, 1)

    # Monthly reset if stale
    db.execute(
        text(
            """
            UPDATE users
            SET
              token_used_month = CASE
                WHEN date_trunc('month', CAST(token_reset_at AS timestamp)) <> date_trunc('month', CAST(:month_start AS timestamp))
                THEN 0 ELSE token_used_month END,
              token_reset_at   = CASE
                WHEN date_trunc('month', CAST(token_reset_at AS timestamp)) <> date_trunc('month', CAST(:month_start AS timestamp))
                THEN :month_start ELSE token_reset_at END
            WHERE id = :user_id
            """
        ),
        {"month_start": month_start, "user_id": user_id},
    )
    # Align plan_expires_at with calendar-month budget boundary (same as subscription_service.dependencies).
    db.execute(
        text(
            """
            UPDATE users
            SET plan_expires_at = date_trunc('month', NOW()) + interval '1 month'
            WHERE id = :user_id
              AND subscription IN ('pro', 'enterprise')
              AND (plan_expires_at IS NULL OR plan_expires_at < NOW())
            """
        ),
        {"user_id": user_id},
    )
    db.commit()

    row2 = db.execute(
        text(
            """
            SELECT
              id,
              subscription,
              COALESCE(req_used_today, 0) AS req_used_today,
              COALESCE(req_reset_at, CURRENT_DATE) AS req_reset_at,
              COALESCE(token_used_month, 0) AS token_used_month,
              COALESCE(token_reset_at, date_trunc('month', NOW())::date) AS token_reset_at
            FROM users
            WHERE id = :user_id
            LIMIT 1
            """
        ),
        {"user_id": user_id},
    ).mappings().first()
    return dict(row2) if row2 else dict(row)


def _check_monthly_budget_or_429(db: Session, email: str) -> dict:
    """Enforce monthly token budget only. Raises HTTPException(429) when blocked."""
    u = _ensure_resets_and_fetch_usage(db, email)
    plan = str(u.get("subscription") or "free").strip().lower()
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])
    tok_limit = int(cfg.get("tokens_per_month", 0))

    tok_used = int(u.get("token_used_month") or 0)

    if tok_limit != -1 and (tok_limit - tok_used) <= 0:
        today_d = date.today()
        if today_d.month == 12:
            reset_date = date(today_d.year + 1, 1, 1)
        else:
            reset_date = date(today_d.year, today_d.month + 1, 1)
        resets_on = reset_date.strftime("%B %d, %Y")
        msg = f"Monthly budget finished. Resets {reset_date.strftime('%B %d')}."
        raise HTTPException(
            status_code=429,
            detail={
                "error": "token_budget_exhausted",
                "plan": plan,
                "used": tok_used,
                "limit": tok_limit,
                "resets_on": resets_on,
                "message": msg,
                "upgrade_plan": ("pro" if plan == "free" else "enterprise"),
            },
        )

    return {
        "plan": plan,
        "user_db_id": int(u["id"]),
        "cfg": cfg,
        "tokens_limit_month": tok_limit,
        "tokens_used_month": tok_used,
    }


@contextmanager
def _chat_minute_limit_scope(user_email: str, cfg: dict):
    """Enforce per-minute limits, then release reservation and record actual LLM tokens."""
    enforce_chat_minute_limits(user_email=user_email, cfg=cfg)
    recorded: list[int] = [0]

    def record_minute_tokens(n: int) -> None:
        recorded[0] = max(0, int(n or 0))

    try:
        yield record_minute_tokens
    finally:
        finalize_chat_minute_limits(
            user_email=user_email,
            cfg=cfg,
            actual_tokens=recorded[0],
        )


def _detect_all_categories_safe(question: str) -> list[str]:
    """Detect all categories present in the question with fallback."""
    try:
        from src.subscription_service.dependencies import detect_all_categories

        return detect_all_categories(question)
    except Exception:
        q = (question or "").lower()
        found: list[str] = []
        if "tds" in q:
            found.append("TDS")
        if ("roc" in q) or ("company filing" in q) or ("mca" in q):
            found.append("ROC")
        if "gst" in q:
            found.append("GST")
        if ("income tax" in q) or ("itr" in q) or ("tax rebate" in q):
            found.append("INCOME_TAX")
        # Heuristic parity with subscription dependency detector.
        if "INCOME_TAX" not in found:
            has_income_hint = ("incometax" in q) or ("income-tax" in q) or ("income" in q)
            has_tax_context = any(k in q for k in ("tax", "itr", "gst", "tds", "roc"))
            if has_income_hint and has_tax_context:
                found.append("INCOME_TAX")
        return found or ["GENERAL"]


def _enforce_category_and_language_or_403(question: str, plan: str, cfg: dict) -> dict:
    """Evaluate category/language access and raise only for language blocks."""
    categories_allowed = cfg.get("categories_allowed")
    detected_categories = _detect_all_categories_safe(question)
    access = {
        "detected_categories": detected_categories,
        "allowed_detected": [],
        "blocked_categories": [],
        "all_restricted": False,
        "mixed": False,
    }

    # Enterprise-style unrestricted category access.
    if categories_allowed == "all":
        access["allowed_detected"] = list(detected_categories)
    else:
        allowed_upper = (
            [str(c).strip().upper() for c in categories_allowed]
            if isinstance(categories_allowed, list)
            else ["GST", "INCOME_TAX", "GENERAL"]
        )
        blocked = [cat for cat in detected_categories if cat not in allowed_upper]
        allowed_detected = [cat for cat in detected_categories if cat in allowed_upper]
        access["allowed_detected"] = allowed_detected
        access["blocked_categories"] = blocked
        access["all_restricted"] = bool(blocked and not allowed_detected)
        access["mixed"] = bool(blocked and allowed_detected)

    # Language enforcement based on tier config (enterprise/pro can allow all or specific).
    languages_allowed = cfg.get("languages")
    if languages_allowed != "all":
        q = question or ""
        contains_tamil = any("\u0B80" <= ch <= "\u0BFF" for ch in q)
        contains_devanagari = any("\u0900" <= ch <= "\u097F" for ch in q)
        if contains_tamil or contains_devanagari:
            if isinstance(languages_allowed, list):
                tamil_ok = "ta" in languages_allowed
                hindi_ok = "hi" in languages_allowed
                if (contains_tamil and not tamil_ok) or (contains_devanagari and not hindi_ok):
                    lang_name = "Tamil" if contains_tamil else "Hindi"
                    raise HTTPException(
                        status_code=403,
                        detail={
                            "error": "language_blocked",
                            "message": f"{lang_name} queries require an upgrade to Pro.",
                            "detail": {"plan": plan, "upgrade_url": "/pricing"},
                        },
                    )
            else:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "error": "language_blocked",
                        "message": "Tamil/Hindi queries require an upgrade to Pro.",
                        "detail": {"plan": plan, "upgrade_url": "/pricing"},
                    },
                )
    return access


def _build_blocked_only_message() -> str:
    return "🔒 This content is locked. Upgrade to Pro to access this feature."


def _build_access_controlled_answer(base_answer: str, access: dict) -> str:
    """Format mixed-topic response with restricted-topic blocks."""
    allowed_topics = [str(t).upper() for t in (access.get("allowed_detected") or [])]
    blocked_topics = [str(t).upper() for t in (access.get("blocked_categories") or [])]

    if access.get("all_restricted"):
        return _build_blocked_only_message()

    if not blocked_topics:
        return base_answer

    parts: list[str] = []
    if allowed_topics:
        if len(allowed_topics) == 1:
            parts.append(f"[{allowed_topics[0]}]\n{base_answer}")
        else:
            parts.append(f"[{', '.join(allowed_topics)}]\n{base_answer}")
    else:
        parts.append(base_answer)

    for t in blocked_topics:
        parts.append(f"[{t}]\n⚠️ This topic is available in Pro plan. Please upgrade to continue.")
    return "\n\n".join(parts)


def _build_llm_question_override(question: str, access: dict) -> str:
    """Constrain generation to allowed topics for mixed-topic free-plan queries."""
    if not access.get("mixed"):
        return question
    allowed = [str(x).upper() for x in (access.get("allowed_detected") or [])]
    blocked = [str(x).upper() for x in (access.get("blocked_categories") or [])]
    return (
        f"{question}\n\n"
        f"Answer ONLY about these allowed topics: {', '.join(allowed)}. "
        f"Do NOT explain restricted topics: {', '.join(blocked)}."
    )


# Authenticated email is used as user_id app-wide (DB, sessions). Injected via get_current_user_email.

# Initialize embedding model (shared across requests)
# TODO: Move this to a dedicated ModelService or Singleton to avoid circular imports
try:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
except Exception as e:
    logger.error(f"Failed to load embedding model: {e}")
    embedding_model = None

#the chat creation point
@router.post("/chat")
async def chat(
    payload: dict,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None, description="Reranker type: cross-encoder, cohere, bge, or llm"),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(True, description="Enable hybrid retrieval (dense + sparse BM25)"),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Chat endpoint - KB + LLM = Answer (RAG Pipeline)
    Fintax-style session: if payload.session_id sent and valid → continue that session;
    else create new. Delegates to ChatService.
    """
    start_time = time.time()
    try:
        question = payload.get("question") or payload.get("query_text")
        if not question:
            raise HTTPException(status_code=400, detail="Missing 'question' field")

        logger.info(f"📨 Chat request: {question[:100]}")

        if not current_user_id:
            raise HTTPException(
                status_code=401,
                detail="Authentication required. Use cookie or Authorization: Bearer token.",
            )

        # ------------------------------------------------------------------
        # SESSION OWNERSHIP VALIDATION (before limits)
        # - Allows all plans to continue old chats
        # - Still blocks if session_id is not owned by the user
        # ------------------------------------------------------------------
        session_id_from_frontend = payload.get("session_id") or None
        if session_id_from_frontend:
            sess = crud.get_chat_session_by_session_id(db, str(session_id_from_frontend))
            if not sess:
                # Unified error shape for "reopen/continue old chat" safety rule
                raise HTTPException(
                    status_code=404,
                    detail={"status": "error", "message": "Session not found or access denied"},
                )
            if sess.user_id != current_user_id:
                raise HTTPException(
                    status_code=403,
                    detail={"status": "error", "message": "Session not found or access denied"},
                )

        # ------------------------------------------------------------------
        # LIMITS CHECK (MUST BE FIRST) — stop execution before RAG/LLM
        # ------------------------------------------------------------------
        lim = _check_monthly_budget_or_429(db, current_user_id)
        minute_limit_cfg = dict(lim.get("cfg") or TIER_CONFIG["free"])
        access = _enforce_category_and_language_or_403(
            question=question,
            plan=str(lim.get("plan") or "free"),
            cfg=minute_limit_cfg,
        )

        with _chat_minute_limit_scope(current_user_id or "", minute_limit_cfg) as record_minute_tokens:
            # If every detected topic is restricted, return a soft locked response (no hard error).
            if access.get("all_restricted"):
                return {
                    "status": "success",
                    "answer": _build_blocked_only_message(),
                    "reply": _build_blocked_only_message(),
                    "important_words": [],
                    "language_response": None,
                    "tags": [],
                    "query_id": None,
                    "response_id": None,
                    "message_id": None,
                    "session_id": payload.get("session_id"),
                    "category": (access.get("detected_categories") or ["GENERAL"])[0],
                    "tokens_used": 0,
                    "access_control": access,
                }

            # Fintax-style: frontend sends session_id (from sessionStorage) to continue session.
            # If provided and valid → continue; else create new session.
            is_temporary = payload.get("is_temporary", False)
            user_id = current_user_id

            # Subscription tier config (used for enterprise-only features like larger context/chunks/output tokens).
            tier_cfg = minute_limit_cfg

            # ------------------------------------------------------------------
            # SOFT CAP: max_sessions (when creating a NEW session via /chat)
            # - Only applies when session_id is NOT provided (new chat thread)
            # - Only for non-temporary sessions
            # - Enterprise max_sessions = -1 (unlimited)
            # ------------------------------------------------------------------
            if (not session_id_from_frontend) and (not is_temporary):
                max_sessions = int(tier_cfg.get("max_sessions", -1) or -1)
                if max_sessions != -1:
                    history_days = int(tier_cfg.get("history_days", -1) or -1)
                    cutoff = (datetime.utcnow() - timedelta(days=history_days)) if history_days != -1 else None
                    q = db.query(func.count(models.ChatSession.id)).filter(
                        models.ChatSession.user_id == user_id,
                        models.ChatSession.is_temporary.is_(False),
                    )
                    if cutoff:
                        q = q.filter(models.ChatSession.created_at >= cutoff)
                    session_count = int(q.scalar() or 0)
                    if session_count >= max_sessions:
                        oldest = (
                            db.query(models.ChatSession.session_id)
                            .filter(
                                models.ChatSession.user_id == user_id,
                                models.ChatSession.is_temporary.is_(False),
                            )
                            .order_by(models.ChatSession.created_at.asc())
                            .first()
                        )
                        if oldest and oldest[0]:
                            try:
                                crud.delete_chat_session_cascade(db, str(oldest[0]))
                            except Exception as e:
                                logger.warning("Soft-cap deletion failed for session %s: %s", oldest[0], e, exc_info=True)

            query_create = schemas.QueryCreate(
                query_text=question,
                language=payload.get("language"),
                session_id=session_id_from_frontend,
                is_temporary=is_temporary,
                user_id=user_id,
                query_metadata={
                    "access_control": access,
                    "llm_question_override": (
                        (
                            f"{question}\n\n"
                            f"Answer ONLY about these allowed topics: {', '.join(access.get('allowed_detected') or [])}. "
                            f"Do NOT explain restricted topics: {', '.join(access.get('blocked_categories') or [])}."
                        )
                        if access.get("mixed")
                        else question
                    ),
                },
            )

            service = ChatService(
                db,
                embedding_model,
                tier_config=dict(tier_cfg),
                subscription_plan=str(lim.get("plan") or "free"),
            )
            result = await service.process_chat(
                payload=query_create,
                reranking_enabled=reranking_enabled,
                reranker_type=reranker_type,
                limit=limit,
                hybrid_retrieval_enabled=hybrid_retrieval_enabled,
                query_expansion_enabled=True,  # Default for chat endpoint
            )

            # Add restricted topic blocks for mixed queries in strict format.
            if access.get("mixed"):
                result["answer"] = _build_access_controlled_answer(result.get("answer") or "", access)

            record_minute_tokens(int(result.get("tokens_used") or 0))

            # -------------------------------------------------------------
            # Subscription usage tracking (atomic SQL update, no race)
            # -------------------------------------------------------------
            _track_usage_atomic(
                db,
                email=current_user_id or "",
                tokens_used=int(result.get("tokens_used") or 0),
                prompt_tokens=int(result.get("prompt_tokens") or 0),
                completion_tokens=int(result.get("completion_tokens") or 0),
            )

            spent = int(result.get("tokens_used") or 0)
            tok_lim = int(lim.get("tokens_limit_month") or 0)
            tok_before = int(lim.get("tokens_used_month") or 0)
            remaining_after = (
                max(0, tok_lim - tok_before - spent) if tok_lim != -1 else 2**63 - 1
            )
            pct_after = (
                min(100.0, (tok_before + spent) / tok_lim * 100.0) if tok_lim > 0 else 0.0
            )

            # Return format expected by frontend (session_id from active session)
            resp = {
                "status": "success",
                "message": ("Chat continued successfully" if session_id_from_frontend else "Chat created successfully"),
                "answer": result["answer"],
                "reply": result["answer"],
                "important_words": result.get("important_words", []),
                "language_response": result.get("language_response"),
                "tags": result.get("tags", []),
                "query_id": result.get("query_id"),
                "response_id": result.get("response_id"),
                "message_id": result.get("message_id"),
                "session_id": result.get("session_id"),
                "category": result.get("category"),
                # Pass through usage fields for UI if needed
                "tokens_used": result.get("tokens_used", 0),
                "prompt_tokens": result.get("prompt_tokens"),
                "completion_tokens": result.get("completion_tokens"),
                "finish_reason": result.get("finish_reason"),
                "max_output_used": result.get("max_output_used"),
                "plan_max_output": result.get("plan_max_output"),
                "budget_remaining": remaining_after,
                "budget_warning": remaining_after < 50_000 if tok_lim != -1 else False,
                "pct_tokens_used": pct_after,
                "access_control": access,
                "web_search_used": result.get("web_search_used", False),
                "web_sources": result.get("web_sources") or [],
                "web_search_reason": result.get("web_search_reason"),
            }
            return resp

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/new")
async def new_chat(
    payload: dict = {},
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Create a new session and return new session_id. Previous history is not removed (no soft delete).
    Router delegates to session_service; no DB logic here.
    """
    try:
        from src.auth_service.application.session_service import (
            create_new_session,
            enforce_retention_cleanup,
            enforce_session_limits,
        )

        if not current_user_id:
            raise HTTPException(
                status_code=401,
                detail="Authentication required. Use cookie or Authorization: Bearer token.",
            )

        lim = _check_monthly_budget_or_429(db, current_user_id)
        plan = str(lim.get("plan") or "free")
        cfg = dict(lim.get("cfg") or TIER_CONFIG["free"])

        retention = enforce_retention_cleanup(
            db,
            user_id=current_user_id,
            plan_type=plan,
            retention_days=int(cfg.get("history_days") or 0),
        )

        # Session limit enforcement remains unchanged (separate from retention).
        enforcement = enforce_session_limits(
            db,
            user_id=current_user_id,
            plan_type=plan,
            max_sessions=int(cfg.get("max_sessions") or 0),
            retention_days=0,
        )

        if enforcement.get("status") == "blocked":
            # Keep HTTP 200 so frontend can still clear UI safely, but do not create session.
            return enforcement

        new_session = create_new_session(db, current_user_id)

        return {
            "status": "success",
            "session_id": new_session.session_id,
            "message": "New chat session created",
            "retention": retention,
            "enforcement": enforcement,
        }
    except Exception as e:
        logger.error(f"❌ New chat session creation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query")
async def query_rag(
    payload: schemas.QueryCreate,
    db: Session = Depends(get_db),
    query_expansion_enabled: bool = Query(True, description="Enable query expansion (default: True)"),
    expansion_strategy: str = Query(None, description="Expansion strategy: static, llm, hybrid, module_wise, or token_optimized"),
    reranking_enabled: bool = Query(True),
    hybrid_retrieval_enabled: bool = Query(True),
    reranker_type: str = Query(None, description="Reranker type: cross-encoder, cohere, bge, or llm"),
    limit: int = Query(5)
):
    """
    Full RAG Pipeline Endpoint
    Delegates to ChatService.
    """
    try:
        service = ChatService(db, embedding_model)
        return await service.process_chat(
            payload=payload,
            reranking_enabled=reranking_enabled,
            reranker_type=reranker_type,
            limit=limit,
            hybrid_retrieval_enabled=hybrid_retrieval_enabled,
            query_expansion_enabled=query_expansion_enabled,
            expansion_strategy=expansion_strategy
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Query RAG failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Favourites (messages with react != "no_react")
# =============================================================================

@router.get("/favourites", response_model=list[schemas.ChatMessageOut])
def get_user_favourites(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Get all favourite messages for the current user (across all sessions).
    Requires user_id in X-User-ID header or authorization token.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    
    return crud.get_favourites_by_user(db, current_user_id, limit=limit)


# =============================================================================
# Session history (Fintax-style sidebar)
# =============================================================================

@router.get("/sessions/history")
def get_sessions_history(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return sessions for the current user (exclude deleted), sorted latest first.
    Each session includes session_id, title, updated_at, created_at for sidebar display.
    Requires authenticated user (JWT email as user_id).
    """
    if not current_user_id:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )
    user_id = current_user_id
    # Apply plan-based retention (history_days) for sidebar
    row = _ensure_resets_and_fetch_usage(db, user_id)
    plan = str(row.get("subscription") or "free").strip().lower()
    cfg = TIER_CONFIG.get(plan, TIER_CONFIG["free"])
    history_days = int(cfg.get("history_days", -1) or -1)
    cutoff = (datetime.utcnow() - timedelta(days=history_days)) if history_days != -1 else None

    q = (
        db.query(models.ChatSession)
        .filter(
            models.ChatSession.user_id == user_id,
            models.ChatSession.is_temporary.is_(False),
        )
    )
    if cutoff:
        q = q.filter(models.ChatSession.created_at >= cutoff)
    sessions = q.order_by(models.ChatSession.updated_at.desc()).limit(limit).all()

    try:
        from src.chat_service.application.session_badge_service import calculate_session_badge
    except Exception:
        calculate_session_badge = None

    out = []
    for s in sessions:
        hist = (s.history or {}) if isinstance(s.history, dict) else {}
        title = hist.get("title") or "New chat"
        if not hist.get("title"):
            # keep existing behavior: don't show temporary/no-title items in sidebar
            continue
        if calculate_session_badge:
            try:
                category = calculate_session_badge(db, s.session_id)
            except Exception:
                category = "GENERAL"
        else:
            category = "GENERAL"
        out.append(
            {
                "session_id": s.session_id,
                "title": title,
                "category": category,
                "updated_at": s.updated_at.isoformat() if s.updated_at else None,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
        )
    return out


@router.patch("/sessions/{session_id}/history")
def update_session_history_title(
    session_id: str,
    data: schemas.SessionHistoryTitleUpdate,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Rename chat title for sidebar. Saves to chat_sessions.history.title in database.
    Verifies session belongs to current user.
    """
    if not current_user_id:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )
    user_id = current_user_id
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only rename your own sessions.")
    service = ChatService(db, embedding_model)
    if not service.update_session_title(session_id, data.title, user_id):
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "success", "session_id": session_id, "title": data.title.strip()[:200]}


@router.get("/sessions/{session_id}/messages")
def get_session_messages(
    session_id: str,
    limit: int = Query(500, ge=1, le=1000),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return full conversation for a session: join user_queries + query_responses, order by time ASC.
    Verifies session belongs to current user.
    """
    if not current_user_id:
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Use cookie or Authorization: Bearer token.",
        )
    user_id = current_user_id
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != user_id:
        raise HTTPException(status_code=403, detail="You can only access your own sessions.")
    service = ChatService(db, embedding_model)
    return service.get_session_messages(session_id, limit=limit)


@router.get("/sessions/{session_id}/favourites", response_model=list[schemas.ChatMessageOut])
def get_session_favourites(
    session_id: str,
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Get favourite messages for a specific session.
    Requires authentication (cookie or Authorization: Bearer).
    Verifies that the session belongs to the user.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    
    # Verify session ownership
    session = crud.get_chat_session_by_session_id(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.user_id != current_user_id:
        raise HTTPException(status_code=403, detail="You can only access your own sessions.")
    
    return crud.get_chat_messages_by_session(db, session_id, favourites_only=True, limit=limit)


# =============================================================================
# Single emoji reaction (POST /chat/react, GET /chat/react/{message_id})
# =============================================================================

# =============================================================================
# Edit question & regenerate answer (Fintax-style; same rows, no new tables)
# =============================================================================

@router.post("/chat/edit")
async def chat_edit(
    data: schemas.ChatEditBody,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(True),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Edit user question and regenerate answer. Flow: edit_query (commit) -> hide_future_messages (commit)
    -> regenerate_response (update same query_responses row). No new tables; chat_messages links unchanged.
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")

    # Plan config (used for edit gating + version history)
    usage_row = _ensure_resets_and_fetch_usage(db, current_user_id)
    plan = str(usage_row.get("subscription") or "free").strip().lower()
    cfg = dict(TIER_CONFIG.get(plan, TIER_CONFIG["free"]))
    edit_costs = bool(cfg.get("edit_costs_request", True))

    # Only Free/Pro edits consume a request slot (enterprise edits are "free")
    if edit_costs:
        lim = _check_monthly_budget_or_429(db, current_user_id)
    else:
        lim = {"plan": plan, "cfg": cfg}

    minute_limit_cfg = dict(lim.get("cfg") or cfg)

    with _chat_minute_limit_scope(current_user_id or "", minute_limit_cfg) as record_minute_tokens:
        service = ChatService(db, embedding_model)

        # Save edit version history (Pro/Enterprise only) before overwriting
        if bool(cfg.get("edit_version_history", False)):
            try:
                q_before = crud.get_query_by_id(db, data.query_id)
                if q_before and (q_before.user_id == current_user_id):
                    sid = (q_before.session_id or "").strip()
                    if sid:
                        resp_before = crud.get_response_by_query_id(db, data.query_id)
                        msg_before = crud.get_chat_message_by_session_and_query(db, sid, int(data.query_id))
                        from sqlalchemy import func as _func

                        last_v = (
                            db.query(_func.max(models.SessionEditHistory.version_number))
                            .filter(
                                models.SessionEditHistory.session_id == sid,
                                models.SessionEditHistory.user_id == current_user_id,
                            )
                            .scalar()
                            or 0
                        )
                        db.add(
                            models.SessionEditHistory(
                                session_id=sid,
                                user_id=current_user_id,
                                query_id=int(data.query_id),
                                version_number=int(last_v) + 1,
                                question=str(q_before.query_text or ""),
                                answer=str((resp_before.response_text if resp_before else "") or ""),
                            )
                        )

                        # Also store per-message version history (message_versions)
                        if msg_before:
                            last_mv = (
                                db.query(_func.max(models.MessageVersion.version_number))
                                .filter(models.MessageVersion.message_id == int(msg_before.id))
                                .scalar()
                                or 0
                            )
                            plain = str((resp_before.response_text if resp_before else "") or "")
                            # Backend does not store rendered HTML today; keep raw_html as plain for backward compatibility.
                            db.add(
                                models.MessageVersion(
                                    message_id=int(msg_before.id),
                                    version_number=int(last_mv) + 1,
                                    raw_html_content=plain,
                                    plain_text_content=plain,
                                )
                            )
                        db.commit()
            except Exception as e:
                db.rollback()
                logger.warning("Edit version history save failed: %s", e, exc_info=True)

        # 1. Update user_queries row: query_text + metadata.edited = true; commit in crud
        query_row = service.edit_query(data.query_id, data.new_text.strip(), current_user_id)
        session_id = (query_row and query_row.session_id) or ""
        if not session_id:
            raise HTTPException(status_code=400, detail="Query has no session")
        # 2. Mark all messages after this query in session as hidden (no physical delete)
        service.hide_future_messages(session_id, data.query_id, current_user_id)
        # 3. Enforce limits + category/language for edited question
        access = _enforce_category_and_language_or_403(
            question=data.new_text.strip(),
            plan=str(lim.get("plan") or "free"),
            cfg=minute_limit_cfg,
        )
        tier_cfg = minute_limit_cfg

        # 4a. Fully restricted: persist locked message directly
        if access.get("all_restricted"):
            response_row = crud.get_response_by_query_id(db, data.query_id)
            if not response_row:
                raise HTTPException(status_code=404, detail="Response not found for this query")
            locked_answer = _build_blocked_only_message()
            crud.update_response_content(
                db,
                response_id=response_row.id,
                response_text=locked_answer,
                tags=["access_control_blocked"],
                language_response={},
            )
            row_after = crud.get_query_by_id(db, data.query_id)
            new_category = (getattr(row_after, "category", None) or "GENERAL").strip()
            return {
                "status": "success",
                "answer": locked_answer,
                "query_text": data.new_text.strip(),
                "query_id": data.query_id,
                "response_id": response_row.id,
                "edited": True,
                "category": new_category,
                "access_control": access,
            }

        # 4b. Allowed/mixed: regenerate with allowed-topic override (tier-aware LLM limits)
        rag_service = ChatService(
            db,
            embedding_model,
            tier_config=tier_cfg,
            subscription_plan=str(lim.get("plan") or "free"),
        )
        result = await rag_service.regenerate_response(
            data.query_id,
            reranking_enabled=reranking_enabled,
            reranker_type=reranker_type,
            limit=limit,
            hybrid_retrieval_enabled=hybrid_retrieval_enabled,
            query_expansion_enabled=True,
            question_override=_build_llm_question_override(data.new_text.strip(), access),
        )
        if access.get("mixed"):
            result["answer"] = _build_access_controlled_answer(result.get("answer") or "", access)
            # persist mixed formatted answer so reload shows same safe output
            response_row = crud.get_response_by_query_id(db, data.query_id)
            if response_row:
                crud.update_response_content(
                    db,
                    response_id=response_row.id,
                    response_text=result["answer"],
                    tags=result.get("tags"),
                    language_response=result.get("language_response"),
                )
        # Category is always recomputed from new question text in update_query_text_and_metadata (not reused).
        row_after = crud.get_query_by_id(db, data.query_id)
        new_category = (getattr(row_after, "category", None) or "GENERAL").strip()

        record_minute_tokens(int(result.get("tokens_used") or 0))

        # Usage: only when edit costs a request (FREE/PRO). Enterprise: do not increment.
        if edit_costs:
            _track_usage_atomic(
                db,
                email=current_user_id or "",
                tokens_used=int(result.get("tokens_used") or 0),
                prompt_tokens=int(result.get("prompt_tokens") or 0),
                completion_tokens=int(result.get("completion_tokens") or 0),
            )
        return {
            "status": "success",
            "answer": result["answer"],
            "query_text": data.new_text.strip(),
            "query_id": result["query_id"],
            "response_id": result["response_id"],
            "edited": True,
            "category": new_category,
            "access_control": access,
        }


@router.get("/chat/session/{session_id}/versions")
def get_edit_versions(
    session_id: str,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return edit version history for a session (Pro/Enterprise only).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")

    usage_row = _ensure_resets_and_fetch_usage(db, current_user_id)
    plan = str(usage_row.get("subscription") or "free").strip().lower()
    cfg = dict(TIER_CONFIG.get(plan, TIER_CONFIG["free"]))
    if not bool(cfg.get("edit_version_history", False)):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "feature_not_available",
                "message": "Edit history requires Pro plan.",
                "feature": "edit_version_history",
                "upgrade": "/pricing",
            },
        )

    # Verify session ownership
    sess = crud.get_chat_session_by_session_id(db, session_id)
    if not sess or sess.user_id != current_user_id:
        raise HTTPException(status_code=403, detail="Session not found or access denied")

    rows = (
        db.query(models.SessionEditHistory)
        .filter(
            models.SessionEditHistory.session_id == session_id,
            models.SessionEditHistory.user_id == current_user_id,
        )
        .order_by(models.SessionEditHistory.version_number.desc())
        .limit(100)
        .all()
    )
    return [
        {
            "id": r.id,
            "session_id": r.session_id,
            "query_id": r.query_id,
            "version_number": r.version_number,
            "question": r.question,
            "answer": r.answer,
            "edited_at": r.edited_at.isoformat() if r.edited_at else None,
        }
        for r in rows
    ]


@router.post("/chat/regenerate")
async def chat_regenerate(
    data: schemas.ChatRegenerateBody,
    db: Session = Depends(get_db),
    reranking_enabled: bool = Query(True),
    reranker_type: str = Query(None),
    limit: int = Query(5),
    hybrid_retrieval_enabled: bool = Query(True),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Regenerate answer for the same question (no edit). Updates existing query_responses row;
    chat_messages and user_queries unchanged. Router delegates to service (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required.")
    # Verify query belongs to user's session
    query_row = crud.get_query_by_id(db, data.query_id)
    if not query_row:
        raise HTTPException(status_code=404, detail="Query not found")
    session = crud.get_chat_session_by_session_id(db, query_row.session_id or "")
    if not session or session.user_id != current_user_id:
        raise HTTPException(status_code=403, detail="You can only regenerate your own messages")
    lim = _check_monthly_budget_or_429(db, current_user_id)
    minute_limit_cfg = dict(lim.get("cfg") or TIER_CONFIG["free"])
    raw_question = (query_row.query_text or "").strip()
    access = _enforce_category_and_language_or_403(
        question=raw_question,
        plan=str(lim.get("plan") or "free"),
        cfg=minute_limit_cfg,
    )

    with _chat_minute_limit_scope(current_user_id or "", minute_limit_cfg) as record_minute_tokens:
        if access.get("all_restricted"):
            response_row = crud.get_response_by_query_id(db, data.query_id)
            if not response_row:
                raise HTTPException(status_code=404, detail="Response not found for this query")
            locked_answer = _build_blocked_only_message()
            crud.update_response_content(
                db,
                response_id=response_row.id,
                response_text=locked_answer,
                tags=["access_control_blocked"],
                language_response={},
            )
            return {
                "status": "success",
                "answer": locked_answer,
                "query_id": data.query_id,
                "response_id": response_row.id,
                "access_control": access,
            }

        tier_cfg = minute_limit_cfg
        service = ChatService(
            db,
            embedding_model,
            tier_config=tier_cfg,
            subscription_plan=str(lim.get("plan") or "free"),
        )
        result = await service.regenerate_response(
            data.query_id,
            reranking_enabled=reranking_enabled,
            reranker_type=reranker_type,
            limit=limit,
            hybrid_retrieval_enabled=hybrid_retrieval_enabled,
            query_expansion_enabled=True,
            question_override=_build_llm_question_override(raw_question, access),
        )
        if access.get("mixed"):
            result["answer"] = _build_access_controlled_answer(result.get("answer") or "", access)
            response_row = crud.get_response_by_query_id(db, data.query_id)
            if response_row:
                crud.update_response_content(
                    db,
                    response_id=response_row.id,
                    response_text=result["answer"],
                    tags=result.get("tags"),
                    language_response=result.get("language_response"),
                )

        record_minute_tokens(int(result.get("tokens_used") or 0))

        return {
            "status": "success",
            "answer": result["answer"],
            "query_id": result["query_id"],
            "response_id": result["response_id"],
            "access_control": access,
            "web_search_used": result.get("web_search_used", False),
            "web_sources": result.get("web_sources") or [],
            "web_search_reason": result.get("web_search_reason"),
        }


@router.post("/chat/react", response_model=schemas.ChatMessageOut)
def set_reaction(
    data: schemas.ReactSetBody,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Set the single emoji reaction for a message. Only for messages in the user's session.
    Empty emoji → store "no_react". Router delegates to service (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    if not crud.verify_message_ownership(db, data.message_id, current_user_id):
        raise HTTPException(status_code=403, detail="You can only react to your own messages.")
    service = ChatService(db, embedding_model)
    return service.set_message_reaction(data.message_id, current_user_id, data.emoji)


@router.get("/chat/react/{message_id}", response_model=schemas.ReactGetResponse)
def get_reaction(
    message_id: int,
    db: Session = Depends(get_db),
    current_user_id: Optional[str] = Depends(get_current_user_email),
):
    """
    Return the stored emoji for the message (or "no_react").
    Router delegates to service (no DB logic here).
    """
    if not current_user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Use cookie or Authorization: Bearer token.")
    if not crud.verify_message_ownership(db, message_id, current_user_id):
        raise HTTPException(status_code=403, detail="You can only view reactions for your own messages.")
    service = ChatService(db, embedding_model)
    emoji = service.get_message_reaction(message_id)
    return schemas.ReactGetResponse(emoji=emoji)