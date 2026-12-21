"""Lightweight per-session and global daily rate limiter for public demo deployments."""

from __future__ import annotations

import threading
from collections.abc import MutableMapping
from datetime import date
from typing import Any, Literal

DEFAULT_MAX_DAILY_CALLS = 50
DEFAULT_MAX_SESSION_EXTRACTIONS = 5
DEFAULT_MAX_SESSION_QUICK_EDITS = 10

ActionKind = Literal["extract", "quick_edit"]


class DailyRateLimiter:
    """Thread-safe in-memory daily counter shared across Streamlit sessions."""

    def __init__(self, max_daily_calls: int = DEFAULT_MAX_DAILY_CALLS) -> None:
        self.max_daily_calls = max(1, int(max_daily_calls))
        self._lock = threading.Lock()
        self._day: date = date.today()
        self._count: int = 0

    def _reset_if_new_day(self, today: date) -> None:
        if today != self._day:
            self._day = today
            self._count = 0

    def try_consume(self, *, today: date | None = None) -> tuple[bool, int]:
        """Attempt to consume one call from today's quota; returns (allowed, remaining)."""
        current_day = today or date.today()
        with self._lock:
            self._reset_if_new_day(current_day)
            if self._count >= self.max_daily_calls:
                return False, 0
            self._count += 1
            return True, self.max_daily_calls - self._count

    def remaining(self, *, today: date | None = None) -> int:
        """Return remaining calls for today without consuming quota."""
        current_day = today or date.today()
        with self._lock:
            self._reset_if_new_day(current_day)
            return max(0, self.max_daily_calls - self._count)


def check_and_consume_quota(
    session_state: MutableMapping[str, Any],
    daily_limiter: DailyRateLimiter | None,
    *,
    action: ActionKind,
    max_session_extractions: int = DEFAULT_MAX_SESSION_EXTRACTIONS,
    max_session_quick_edits: int = DEFAULT_MAX_SESSION_QUICK_EDITS,
    today: date | None = None,
) -> tuple[bool, str | None]:
    """Enforce per-session and global daily caps before invoking Gemini."""
    if action == "extract":
        key = "demo_extractions_used"
        limit = max(1, int(max_session_extractions))
        label = "order extractions"
    else:
        key = "demo_quick_edits_used"
        limit = max(1, int(max_session_quick_edits))
        label = "AI Quick Edits"

    used = int(session_state.get(key, 0))
    if used >= limit:
        return (
            False,
            f"Demo session limit reached ({limit} {label} per session). "
            "Refresh the page to start a fresh session, or run the repo locally with your own Gemini API key.",
        )

    if daily_limiter is not None:
        allowed, _remaining = daily_limiter.try_consume(today=today)
        if not allowed:
            return (
                False,
                "Today's shared public demo quota has been reached. "
                "Please check back tomorrow, or clone the repo from GitHub to run locally with a free Gemini API key.",
            )

    session_state[key] = used + 1
    return True, None
