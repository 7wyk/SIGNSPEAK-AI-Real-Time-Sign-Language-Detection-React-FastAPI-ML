"""
API tests for the SignSpeak AI FastAPI backend.

Run from the backend directory:
    python -m pytest -v
"""

import time

import cv2
import httpx
import numpy as np
import pytest

from app.services import translation_service


# ------------------------------------------------------------------ helpers

def _frame_bytes(width=640, height=480, value=30) -> bytes:
    frame = np.full((height, width, 3), value, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    assert ok
    return buffer.tobytes()


def _new_ticket(client) -> str:
    response = client.post("/detection/session")
    assert response.status_code == 200, response.text
    return response.json()["ticket"]


# --------------------------------------------------------------------- basics

def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["message"] == "SignSpeak AI API"
    assert data["version"] == "3.0.0"


def test_health_reports_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["classes"] == 250
    assert data["seq_len"] == 64
    assert data["active_sessions"] >= 0


def test_auth_endpoints_are_gone(client):
    assert client.post("/login", json={"username": "a", "password": "b"}).status_code == 404
    assert client.post("/register", json={"username": "a", "password": "b"}).status_code == 404


def test_cors_headers(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_rejects_unknown_origin(client):
    response = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.headers.get("access-control-allow-origin") is None


# ------------------------------------------------------------------- sessions

def test_session_ticket_issued(client):
    response = client.post("/detection/session")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["ticket"]) >= 20
    assert data["ws_url"] == "/ws/detection"
    assert data["buffer_size"] == 64
    assert data["expires_in"] > 0


def test_detection_status(client):
    response = client.get("/detection/status")
    assert response.status_code == 200
    data = response.json()
    assert data["max_sessions"] >= 1
    assert "accepting" in data


def test_ticket_is_single_use(client):
    from app.routes.detection import tickets

    ticket, _ = tickets.issue()
    assert tickets.consume(ticket) is True
    assert tickets.consume(ticket) is False


def test_expired_ticket_is_rejected():
    from app.services.session_service import SessionTicketStore

    store = SessionTicketStore(ttl_seconds=0)
    ticket, _ = store.issue()
    time.sleep(0.05)
    assert store.consume(ticket) is False


# ---------------------------------------------------------------- websocket

def test_ws_rejects_missing_ticket(client):
    from starlette.websockets import WebSocketDisconnect

    with client.websocket_connect("/ws/detection") as websocket:
        assert websocket.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as excinfo:
            websocket.receive_json()
    assert excinfo.value.code == 4401


def test_ws_rejects_invalid_ticket(client):
    from starlette.websockets import WebSocketDisconnect

    with client.websocket_connect("/ws/detection?ticket=not-a-real-ticket") as websocket:
        assert websocket.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as excinfo:
            websocket.receive_json()
    assert excinfo.value.code == 4401


def test_ws_ready_and_frame_processing(client):
    """Full path: ticket -> ready event -> JPEG frames -> prediction events.

    Frames are sent one at a time and their event awaited, because the backend
    deliberately coalesces/queues only the newest frame (stale frames are dropped).
    """
    ticket = _new_ticket(client)
    with client.websocket_connect(f"/ws/detection?ticket={ticket}") as websocket:
        ready = websocket.receive_json()
        assert ready["type"] == "ready"
        assert ready["classes"] == 250
        assert ready["seq_len"] == 64

        frame = _frame_bytes()
        events = []
        for _ in range(3):
            websocket.send_bytes(frame)
            event = websocket.receive_json()
            assert event["type"] == "prediction"
            events.append(event)
            time.sleep(0.06)

        prediction = events[-1]
        assert 0.0 <= prediction["confidence"] <= 1.0
        assert prediction["status"] in {"no_hand", "buffering", "predicting"}
        assert prediction["hand_detected"] is False  # blank frame: no hand
        assert isinstance(prediction["sentence"], str)


def test_ws_invalid_frame_reports_error(client):
    ticket = _new_ticket(client)
    with client.websocket_connect(f"/ws/detection?ticket={ticket}") as websocket:
        assert websocket.receive_json()["type"] == "ready"
        websocket.send_bytes(b"this is definitely not a jpeg")
        event = websocket.receive_json()
        assert event["type"] == "error"
        assert "decodable" in event["message"]
        # The session must survive a bad frame and keep accepting input.
        # Wait past the server's minimum frame interval or the frame is throttled.
        time.sleep(0.06)
        websocket.send_bytes(_frame_bytes())
        assert websocket.receive_json()["type"] == "prediction"


def test_ws_control_messages_edit_sentence(client):
    ticket = _new_ticket(client)
    with client.websocket_connect(f"/ws/detection?ticket={ticket}") as websocket:
        assert websocket.receive_json()["type"] == "ready"

        websocket.send_json({"action": "set_sentence", "text": "hello mom"})
        event = websocket.receive_json()
        assert event["type"] == "sentence"
        assert event["sentence"] == "hello mom"

        websocket.send_json({"action": "clear"})
        event = websocket.receive_json()
        assert event["type"] == "sentence"
        assert event["sentence"] == ""


def test_ws_rejects_oversized_frame(client):
    from app.config import settings

    ticket = _new_ticket(client)
    with client.websocket_connect(f"/ws/detection?ticket={ticket}") as websocket:
        assert websocket.receive_json()["type"] == "ready"
        websocket.send_bytes(b"\x00" * (settings.MAX_FRAME_BYTES + 1))
        event = websocket.receive_json()
        assert event["type"] == "error"
        assert "too large" in event["message"].lower()


def test_ws_disconnect_releases_session(client):
    from app.routes.detection import registry

    baseline = registry.active
    ticket = _new_ticket(client)
    with client.websocket_connect(f"/ws/detection?ticket={ticket}") as websocket:
        assert websocket.receive_json()["type"] == "ready"
    deadline = time.time() + 5
    while registry.active > baseline and time.time() < deadline:
        time.sleep(0.05)
    assert registry.active <= baseline


# ------------------------------------------------------------------ feedback

def test_feedback_submit(client, tmp_path, monkeypatch):
    from app.config import settings

    target = tmp_path / "feedback.json"
    monkeypatch.setattr(settings, "FEEDBACK_FILE", str(target))

    response = client.post("/feedback", json={"feedback": "Great app!"})
    assert response.status_code == 200
    assert response.json()["success"] is True
    assert target.exists()
    assert "Great app!" in target.read_text(encoding="utf-8")


def test_feedback_missing_field(client):
    assert client.post("/feedback", json={}).status_code == 422


def test_feedback_empty_is_rejected(client, tmp_path, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "FEEDBACK_FILE", str(tmp_path / "feedback.json"))
    response = client.post("/feedback", json={"feedback": "   "})
    assert response.json()["success"] is False


def test_feedback_too_long_is_rejected(client, tmp_path, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "FEEDBACK_FILE", str(tmp_path / "feedback.json"))
    response = client.post("/feedback", json={"feedback": "x" * (settings.MAX_FEEDBACK_CHARS + 1)})
    assert response.json()["success"] is False
    assert "at most" in response.json()["message"]


# --------------------------------------------------------------- translation

def test_translate_missing_fields(client):
    assert client.post("/translate", json={}).status_code == 422


def test_translate_rejects_unsupported_language(client):
    response = client.post("/translate", json={"text": "hello", "language": "klingon"})
    assert response.status_code == 200
    assert response.json()["success"] is False


@pytest.fixture
def mock_google_translate(monkeypatch):
    """Serve a canned Google translate response without touching the network."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.params)
        return httpx.Response(
            200,
            json=[[["नमस्ते", "hello", None, None, 1]], None, "en"],
        )

    fake_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(translation_service, "_client", fake_client)
    translation_service._cache.clear()
    yield calls


def test_translate_success(client, mock_google_translate):
    response = client.post("/translate", json={"text": "hello", "language": "hindi"})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["translated_text"] == "नमस्ते"
    assert data["original_text"] == "hello"
    assert mock_google_translate[0]["tl"] == "hi"


def test_translate_language_codes(client, mock_google_translate):
    for language, code in (("kannada", "kn"), ("malayalam", "ml"), ("Hindi", "hi")):
        translation_service._cache.clear()
        response = client.post("/translate", json={"text": "hello", "language": language})
        assert response.json()["success"] is True
        assert mock_google_translate[-1]["tl"] == code


def test_translate_caches_repeat_requests(client, mock_google_translate):
    translation_service._cache.clear()
    client.post("/translate", json={"text": "hello", "language": "hindi"})
    client.post("/translate", json={"text": "hello", "language": "hindi"})
    assert len(mock_google_translate) == 1


def test_translate_falls_back_when_google_is_rate_limited(client, monkeypatch):
    """A 429 from the first host must fall through to the mirror, then MyMemory."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "translate.googleapis.com":
            return httpx.Response(429)
        if request.url.host == "clients5.google.com":
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={"responseStatus": 200, "responseData": {"translatedText": "नमस्ते"}},
        )

    monkeypatch.setattr(
        translation_service, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    translation_service._cache.clear()
    response = client.post("/translate", json={"text": "hello", "language": "hindi"})
    data = response.json()
    assert data["success"] is True
    assert data["translated_text"] == "नमस्ते"
    # 429 -> retried once, then the mirror host, then the independent provider.
    assert calls[0] == "translate.googleapis.com"
    assert "clients5.google.com" in calls
    assert calls[-1] == "api.mymemory.translated.net"


def test_translate_handles_upstream_failure(client, monkeypatch):
    def handler(request):
        return httpx.Response(503)

    monkeypatch.setattr(
        translation_service,
        "_client",
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    translation_service._cache.clear()
    response = client.post("/translate", json={"text": "hello", "language": "hindi"})
    assert response.status_code == 200
    assert response.json()["success"] is False
    assert "unavailable" in response.json()["message"]
