"""
Cloud detection routes.

    POST /detection/session  -> short-lived, single-use WebSocket ticket
    GET  /detection/status   -> session capacity
    WS   /ws/detection       -> browser webcam frames + prediction events

There is no server-side webcam access anywhere: the browser captures frames and
streams them here.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from ..config import settings
from ..ml.asl_transformer.inference import get_engine
from ..ml.asl_transformer.prediction_manager import (
    BUFFER_SIZE,
    CONFIDENCE_THRESHOLD,
    MIN_FRAMES_FOR_PREDICTION,
)
from ..schemas import DetectionSessionResponse, SessionStatusResponse
from ..services.detection_service import FrameError, DetectionSession
from ..services.session_service import DetectionSessionRegistry, SessionTicketStore

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Detection"])

tickets = SessionTicketStore(ttl_seconds=settings.SESSION_TICKET_TTL_SECONDS)
registry = DetectionSessionRegistry(max_sessions=settings.MAX_CONCURRENT_SESSIONS)

WS_PATH = "/ws/detection"

# WebSocket close codes (application range)
CLOSE_INVALID_TICKET = 4401
CLOSE_CAPACITY = 4429
CLOSE_SETUP_FAILED = 1011
CLOSE_TIMEOUT = 4408


@router.post(
    "/detection/session",
    response_model=DetectionSessionResponse,
    summary="Create a detection session ticket",
    description=(
        "Issues a short-lived, single-use ticket for the detection WebSocket. "
        "Called by the browser before opening the socket; no account is required."
    ),
)
async def create_detection_session():
    """Create a ticket. Fails fast when the instance is already at capacity."""
    if not registry.accepting:
        from fastapi import HTTPException

        raise HTTPException(status_code=429, detail="All detection sessions are busy")

    ticket, ttl = tickets.issue()
    return DetectionSessionResponse(
        success=True,
        ticket=ticket,
        expires_in=ttl,
        ws_url=WS_PATH,
        buffer_size=BUFFER_SIZE,
        min_frames=MIN_FRAMES_FOR_PREDICTION,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        max_frame_bytes=settings.MAX_FRAME_BYTES,
    )


@router.get(
    "/detection/status",
    response_model=SessionStatusResponse,
    summary="Detection capacity",
    description="How many detection sessions are currently active.",
)
async def detection_status():
    return SessionStatusResponse(
        active_sessions=registry.active,
        max_sessions=registry.max_sessions,
        accepting=registry.accepting,
    )


def _cleanup_session(session: DetectionSession) -> None:
    """Free a session's MediaPipe detectors and worker thread."""
    try:
        session.close()
    except Exception:  # pragma: no cover - best effort
        logger.exception("Failed to close detection session cleanly")


async def _receive_loop(session: DetectionSession, websocket: WebSocket) -> None:
    """Forward browser frames and control messages into the session."""
    while True:
        try:
            message = await websocket.receive()
        except RuntimeError:
            return
        if message["type"] == "websocket.disconnect":
            return

        payload = message.get("bytes")
        if payload:
            try:
                session.submit_frame(payload)
            except FrameError as exc:
                session.enqueue({"type": "error", "message": str(exc)})
            continue

        raw_text = message.get("text")
        if not raw_text:
            continue
        try:
            command = json.loads(raw_text)
        except json.JSONDecodeError:
            session.enqueue({"type": "error", "message": "Control message must be JSON"})
            continue
        if not isinstance(command, dict):
            continue
        session.enqueue(session.command(str(command.get("action", "")), command.get("text")))


async def _send_loop(session: DetectionSession, websocket: WebSocket) -> None:
    """Stream prediction events to the browser until the session expires."""
    deadline = time.monotonic() + settings.SESSION_MAX_SECONDS
    while time.monotonic() < deadline:
        event = await asyncio.to_thread(session.next_result, 0.25)
        if event is not None:
            await websocket.send_json(event)


@router.websocket(WS_PATH)
async def detection_socket(websocket: WebSocket, ticket: str | None = Query(default=None)):
    """Authenticated-by-ticket WebSocket for browser webcam frame submission."""
    await websocket.accept()

    if not tickets.consume(ticket):
        await websocket.send_json({"type": "error", "message": "Invalid or expired session ticket"})
        await websocket.close(code=CLOSE_INVALID_TICKET)
        return

    if not registry.try_acquire():
        await websocket.send_json({"type": "error", "message": "Detection capacity reached"})
        await websocket.close(code=CLOSE_CAPACITY)
        return

    session: DetectionSession | None = None
    try:
        engine = get_engine()
        try:
            # Detector construction is CPU/IO bound; keep it off the event loop.
            session = await asyncio.to_thread(DetectionSession, engine)
        except Exception:
            logger.exception("Could not start detection session")
            await websocket.send_json(
                {"type": "error", "message": "Detection engine is not available"}
            )
            await websocket.close(code=CLOSE_SETUP_FAILED)
            return

        await websocket.send_json(
            {
                "type": "ready",
                "classes": engine.config.n_classes,
                "seq_len": engine.seq_len,
                "buffer_size": BUFFER_SIZE,
                "min_frames": MIN_FRAMES_FOR_PREDICTION,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "max_frame_bytes": settings.MAX_FRAME_BYTES,
            }
        )

        tasks = [
            asyncio.create_task(_receive_loop(session, websocket)),
            asyncio.create_task(_send_loop(session, websocket)),
        ]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

        deadline_expired = time.monotonic() >= session.started_at + settings.SESSION_MAX_SECONDS
        if deadline_expired:
            logger.info("Detection session reached its maximum duration")
            try:
                await websocket.close(code=CLOSE_TIMEOUT)
            except RuntimeError:
                pass

    except WebSocketDisconnect:
        logger.info("Detection client disconnected")
    except Exception:
        logger.exception("Unexpected detection WebSocket error")
    finally:
        # Release the slot and free the detectors without awaiting: if this task is
        # cancelled by the client disconnecting, an ``await`` here could be
        # interrupted and leak the session slot.
        registry.release()
        if session is not None:
            logger.info("Detection session closed: %s", session.stats())
            threading.Thread(
                target=_cleanup_session, args=(session,), daemon=True, name="asl-session-close"
            ).start()
