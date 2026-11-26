"""
Short-lived, single-use WebSocket session tickets and the concurrent-session registry.

A browser first calls ``POST /detection/session``. That returns an opaque random
ticket (never a long-lived credential) valid for ``SESSION_TICKET_TTL_SECONDS`` and
usable exactly once, when the WebSocket is opened. Tickets live only in this process'
memory, which matches the single-process Uvicorn deployment used on Render.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time

logger = logging.getLogger(__name__)


class SessionTicketStore:
    """In-memory, single-use, expiring tickets."""

    def __init__(self, ttl_seconds: int = 60, max_pending: int = 64):
        self.ttl_seconds = ttl_seconds
        self.max_pending = max_pending
        self._tickets: dict[str, float] = {}
        self._lock = threading.Lock()

    def issue(self) -> tuple[str, int]:
        """Create a ticket and return ``(ticket, expires_in_seconds)``."""
        self._purge()
        ticket = secrets.token_urlsafe(32)
        with self._lock:
            # Bound memory: drop the oldest ticket if too many are outstanding.
            if len(self._tickets) >= self.max_pending:
                oldest = min(self._tickets, key=self._tickets.get)
                self._tickets.pop(oldest, None)
            self._tickets[ticket] = time.monotonic() + self.ttl_seconds
        return ticket, self.ttl_seconds

    def consume(self, ticket: str | None) -> bool:
        """Validate and invalidate a ticket. Returns False if unknown or expired."""
        if not ticket:
            return False
        self._purge()
        with self._lock:
            expiry = self._tickets.pop(ticket, None)
        if expiry is None:
            return False
        # ``<=`` so a zero-TTL ticket is invalid immediately (monotonic clocks on
        # some platforms only tick every ~15 ms).
        if expiry <= time.monotonic():
            return False
        return True

    def _purge(self) -> None:
        now = time.monotonic()
        with self._lock:
            expired = [key for key, expiry in self._tickets.items() if expiry <= now]
            for key in expired:
                self._tickets.pop(key, None)

    def __len__(self) -> int:  # pragma: no cover - diagnostics
        with self._lock:
            return len(self._tickets)


class DetectionSessionRegistry:
    """Bounds how many detection WebSockets may run at the same time."""

    def __init__(self, max_sessions: int = 4):
        self.max_sessions = max_sessions
        self._active = 0
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            if self._active >= self.max_sessions:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    @property
    def accepting(self) -> bool:
        with self._lock:
            return self._active < self.max_sessions
