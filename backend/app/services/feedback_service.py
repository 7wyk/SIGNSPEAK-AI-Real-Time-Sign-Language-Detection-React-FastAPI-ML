"""
Feedback storage.

Feedback is stored in a JSON file (no user accounts, no database). Writes are
serialised with a lock and written atomically (temp file + replace) so concurrent
public submissions cannot corrupt the file.

Persistence note: on Render's ephemeral filesystem this file is reset on every
deploy/restart. That is acceptable for anonymous feedback; if durable storage is
required, the minimal change is to point ``FEEDBACK_FILE`` at a Render persistent
disk (mounted path) or replace this service with a small Postgres/SQLite table. No
database is introduced here.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone

from ..config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_MAX_ENTRIES = 5000


def _load() -> list:
    if not os.path.exists(settings.FEEDBACK_FILE):
        return []
    try:
        with open(settings.FEEDBACK_FILE, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read feedback file: %s", exc)
        return []


def _save(entries: list) -> None:
    path = settings.FEEDBACK_FILE
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    # Atomic replace so a crash mid-write cannot truncate the file.
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=directory, delete=False, suffix=".tmp"
    ) as handle:
        json.dump(entries, handle, indent=2, ensure_ascii=False)
        temp_path = handle.name
    os.replace(temp_path, path)


def add_feedback(feedback_text: str) -> None:
    """Append a validated feedback entry with a UTC timestamp."""
    text = feedback_text.strip()
    if not text:
        raise ValueError("Feedback text is empty")
    if len(text) > settings.MAX_FEEDBACK_CHARS:
        raise ValueError(f"Feedback exceeds {settings.MAX_FEEDBACK_CHARS} characters")

    with _lock:
        entries = _load()
        entries.append(
            {
                "feedback": text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if len(entries) > _MAX_ENTRIES:
            entries = entries[-_MAX_ENTRIES:]
        _save(entries)
    logger.info("New feedback submitted (%d chars)", len(text))


def count_feedback() -> int:  # pragma: no cover - diagnostics
    with _lock:
        return len(_load())
