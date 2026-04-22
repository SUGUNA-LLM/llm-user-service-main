"""
Per-user sliding-window limits: requests/minute and tokens/minute (in-process).

Uses threading.Lock because chat routes mix async handlers with sync DB work and may run
on a thread pool. Not distributed across workers; each process has its own counters.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict, Tuple

from fastapi import HTTPException

_LOCK = threading.Lock()
# monotonic timestamps within WINDOW_SEC
_REQUEST_TIMES: Dict[str, Deque[float]] = {}
_TOKEN_EVENTS: Dict[str, Deque[Tuple[float, int]]] = {}
# In-flight reservation (max_total_tokens_per_request) per user for parallel-safe TPM checks
_PENDING_TOKEN_RESERVE: Dict[str, int] = {}

WINDOW_SEC = 60.0


def reset_minute_rate_limits_for_testing() -> None:
    """Clear all in-memory counters (unit tests only)."""
    with _LOCK:
        _REQUEST_TIMES.clear()
        _TOKEN_EVENTS.clear()
        _PENDING_TOKEN_RESERVE.clear()


def _deque_for(d: Dict[str, Deque[float]], key: str) -> Deque[float]:
    if key not in d:
        d[key] = deque()
    return d[key]


def _token_deque_for(key: str) -> Deque[Tuple[float, int]]:
    if key not in _TOKEN_EVENTS:
        _TOKEN_EVENTS[key] = deque()
    return _TOKEN_EVENTS[key]


def _prune_times(dq: Deque[float], now: float) -> None:
    while dq and dq[0] < now - WINDOW_SEC:
        dq.popleft()


def _prune_tokens(dq: Deque[Tuple[float, int]], now: float) -> None:
    while dq and dq[0][0] < now - WINDOW_SEC:
        dq.popleft()


def _token_sum(dq: Deque[Tuple[float, int]]) -> int:
    return sum(t for _, t in dq)


def enforce_chat_minute_limits(*, user_email: str, cfg: dict) -> None:
    """
    Reserve one request slot and worst-case token capacity for this call.
    Raises HTTP 429 when over plan limits.
    """
    if not user_email:
        return
    rpm = int(cfg.get("requests_per_minute") or 0)
    tpm = int(cfg.get("tokens_per_minute") or 0)
    if rpm <= 0 or tpm <= 0:
        return

    max_total = max(0, int(cfg.get("max_total_tokens_per_request") or 0))
    now = time.monotonic()

    with _LOCK:
        rt = _deque_for(_REQUEST_TIMES, user_email)
        te = _token_deque_for(user_email)
        _prune_times(rt, now)
        _prune_tokens(te, now)

        if len(rt) >= rpm:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "rate_limit_requests",
                    "message": "Too many requests per minute for your plan. Please wait and retry.",
                    "limit_per_minute": rpm,
                },
            )

        pending = int(_PENDING_TOKEN_RESERVE.get(user_email, 0))
        used_tokens = _token_sum(te)
        remaining = tpm - used_tokens - pending
        if max_total > remaining:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "rate_limit_tokens",
                    "message": "Token usage per minute exceeded for your plan. Please wait and retry.",
                    "limit_tokens_per_minute": tpm,
                },
            )

        rt.append(now)
        _PENDING_TOKEN_RESERVE[user_email] = pending + max_total


def finalize_chat_minute_limits(*, user_email: str, cfg: dict, actual_tokens: int) -> None:
    """
    Release reserved token capacity and record actual LLM tokens for the sliding window.
    Safe to call after enforce_chat_minute_limits(); no-op if nothing was reserved.
    """
    if not user_email:
        return
    tpm = int(cfg.get("tokens_per_minute") or 0)
    if tpm <= 0:
        return

    max_total = max(0, int(cfg.get("max_total_tokens_per_request") or 0))
    now = time.monotonic()
    actual = max(0, int(actual_tokens or 0))

    with _LOCK:
        pending = int(_PENDING_TOKEN_RESERVE.get(user_email, 0)) - max_total
        if pending <= 0:
            _PENDING_TOKEN_RESERVE.pop(user_email, None)
        else:
            _PENDING_TOKEN_RESERVE[user_email] = pending

        te = _token_deque_for(user_email)
        _prune_tokens(te, now)
        if actual > 0:
            te.append((now, actual))
