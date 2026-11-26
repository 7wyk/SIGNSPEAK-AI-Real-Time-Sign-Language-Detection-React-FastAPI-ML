"""
Cloud detection pipeline.

The browser owns the webcam; this service receives JPEG frames over a WebSocket,
decodes them with OpenCV, extracts 390 MediaPipe features, keeps a 64-frame sliding
window and runs the shared pretrained Transformer.

Each session has its own landmark extractor, frame buffer, stability counter and
sentence. Only the model weights are shared (read-only, serialised inference).

Threading model per session:
    WS receiver coroutine  ->  submit_frame()  ->  single "latest frame" slot
    worker thread          ->  decode / extract / predict  ->  results queue
    WS sender coroutine    ->  next_result()   ->  JSON events

Because only the newest frame is kept, a slow backend automatically drops stale
frames instead of building an unbounded backlog.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

import cv2
import numpy as np

from ..config import settings
from ..ml.asl_transformer.feature_extraction import LandmarkExtractor
from ..ml.asl_transformer.inference import ASLInferenceEngine
from ..ml.asl_transformer.prediction_manager import (
    BUFFER_SIZE,
    CONFIDENCE_THRESHOLD,
    MIN_FRAMES_FOR_PREDICTION,
    PredictionManager,
)

logger = logging.getLogger(__name__)

MAX_FRAME_WIDTH = 640
MIN_FRAME_DIMENSION = 64


class FrameError(Exception):
    """Raised when an incoming frame cannot be accepted."""


def decode_frame(raw: bytes) -> np.ndarray:
    """Validate and decode a JPEG/PNG frame into a BGR ndarray."""
    if not raw:
        raise FrameError("Empty frame")
    if len(raw) > settings.MAX_FRAME_BYTES:
        raise FrameError("Frame too large")

    buffer = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise FrameError("Frame is not a decodable image")

    height, width = frame.shape[:2]
    if height < MIN_FRAME_DIMENSION or width < MIN_FRAME_DIMENSION:
        raise FrameError("Frame resolution too small")

    if width > MAX_FRAME_WIDTH:
        scale = MAX_FRAME_WIDTH / float(width)
        frame = cv2.resize(
            frame,
            (MAX_FRAME_WIDTH, int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return frame


class DetectionSession:
    """One user's detection session (own detectors, buffer, sentence)."""

    def __init__(self, engine: ASLInferenceEngine):
        self.engine = engine
        self.extractor = LandmarkExtractor(settings.MEDIAPIPE_MODEL_DIR)
        self.prediction = PredictionManager(
            seq_len=engine.seq_len,
            n_features=engine.n_features,
            class_names=engine.class_names,
        )

        self._latest_frame: bytes | None = None
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._last_submit = 0.0

        self.results: queue.Queue = queue.Queue(maxsize=8)
        self._dropped_frames = 0
        self.started_at = time.monotonic()
        self.closed = False

        self._worker = threading.Thread(
            target=self._worker_loop, daemon=True, name="asl-session-worker"
        )
        self._worker.start()

    # --------------------------------------------------------------- input side
    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def submit_frame(self, raw: bytes) -> bool:
        """Queue the newest frame for processing. Returns False when throttled."""
        if self.closed:
            return False
        if len(raw) > settings.MAX_FRAME_BYTES:
            raise FrameError("Frame too large")

        now = time.monotonic()
        if (now - self._last_submit) * 1000.0 < settings.MIN_FRAME_INTERVAL_MS:
            self._dropped_frames += 1
            return False
        self._last_submit = now

        with self._frame_lock:
            if self._latest_frame is not None:
                self._dropped_frames += 1
            self._latest_frame = raw
        self._frame_event.set()
        return True

    # -------------------------------------------------------------- output side
    def _push(self, event: dict) -> None:
        try:
            self.results.put_nowait(event)
        except queue.Full:
            # Drop the oldest event so the client always sees fresh predictions.
            try:
                self.results.get_nowait()
                self.results.put_nowait(event)
            except queue.Empty:  # pragma: no cover - race, ignore
                pass

    def enqueue(self, event: dict) -> None:
        """Publish an event to the WebSocket sender (thread-safe)."""
        self._push(event)

    def next_result(self, timeout: float = 0.5) -> dict | None:
        """Block (in a worker thread) for the next event."""
        try:
            return self.results.get(timeout=timeout)
        except queue.Empty:
            return None

    # -------------------------------------------------------------- processing
    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._frame_event.wait(timeout=0.2):
                continue
            self._frame_event.clear()

            with self._frame_lock:
                raw = self._latest_frame
                self._latest_frame = None
            if raw is None:
                continue

            try:
                event = self._process_frame(raw)
            except FrameError as exc:
                event = {"type": "error", "message": str(exc)}
            except Exception:
                logger.exception("Frame processing failed")
                event = {"type": "error", "message": "Frame processing failed"}

            if event is not None:
                self._push(event)

    def _process_frame(self, raw: bytes) -> dict | None:
        frame = decode_frame(raw)

        if settings.FLIP_FRAMES:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        features, hand_detected = self.extractor.extract(rgb)

        sequence = self.prediction.observe(features, hand_detected)

        top: list[tuple[str, float]] = []
        accepted = None
        if sequence is not None:
            top = self.engine.predict(sequence)
            accepted = self.prediction.register_prediction(top)

        best_sign = top[0][0] if top else None
        best_conf = top[0][1] if top else 0.0

        return {
            "type": "prediction",
            "sign": best_sign,
            "confidence": round(best_conf, 4),
            "top": [
                {"sign": sign, "confidence": round(conf, 4)} for sign, conf in top
            ],
            "status": self.prediction.status(hand_detected, bool(top)),
            "hand_detected": hand_detected,
            "buffer_fill": round(self.prediction.buffer_fill, 3),
            "buffer_frames": len(self.prediction.buffer),
            "sentence": self.prediction.sentence.strip(),
            "accepted": accepted,
            "threshold": CONFIDENCE_THRESHOLD,
        }

    # ---------------------------------------------------------------- commands
    def command(self, action: str, text: str | None = None) -> dict:
        """Handle a control message from the client."""
        if action == "clear":
            self.prediction.clear()
            sentence = ""
        elif action == "clear_sentence":
            self.prediction.clear_sentence()
            sentence = ""
        elif action == "set_sentence":
            sentence = self.prediction.set_sentence(text or "")
        elif action == "add_space":
            sentence = self.prediction.add_space()
        elif action == "remove_last_word":
            sentence = self.prediction.remove_last_word()
        else:
            return {"type": "error", "message": f"Unknown command: {action}"}

        return {
            "type": "sentence",
            "sentence": sentence.strip(),
            "buffer_frames": len(self.prediction.buffer),
            "buffer_fill": round(self.prediction.buffer_fill, 3),
        }

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        return {
            "frames_seen": self.prediction.frames_seen,
            "predictions": self.prediction.predictions_made,
            "dropped": self._dropped_frames,
            "uptime": round(time.monotonic() - self.started_at, 1),
        }

    # ---------------------------------------------------------------- teardown
    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._stop_event.set()
        self._frame_event.set()
        self._worker.join(timeout=3.0)
        if self._worker.is_alive():  # pragma: no cover - defensive
            logger.warning("Detection worker did not stop within timeout")
        try:
            self.extractor.close()
        except Exception:  # pragma: no cover - best effort
            logger.exception("Failed to close landmark extractor")

    def __enter__(self) -> "DetectionSession":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = [
    "DetectionSession",
    "FrameError",
    "decode_frame",
    "BUFFER_SIZE",
    "MIN_FRAMES_FOR_PREDICTION",
    "CONFIDENCE_THRESHOLD",
]
