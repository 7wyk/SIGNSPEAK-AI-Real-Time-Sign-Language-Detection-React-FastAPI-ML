"""
Sign language detection service.
Manages the ML model, MediaPipe HandLandmarker, OpenCV camera, and detection state.

Uses the MediaPipe Tasks Vision API (HandLandmarker) since mediapipe 0.10.35
on Python 3.12 no longer ships the legacy mp.solutions module.

Architecture: Producer/Consumer threading
    - Camera thread: captures frames continuously at full camera FPS
    - Inference worker: processes the LATEST frame only (skips stale frames)
    - MJPEG generator: reads the latest processed frame for streaming

The ML pipeline is identical to the original Flask implementation:
- 21 landmarks per hand × 4 values (x, y, z, visibility) = 84 features per hand
- 168 total features (right hand + left hand)
- Same stability threshold of 5 consecutive identical predictions
"""

import logging
import os
import pickle
import threading
import time

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)

from ..config import settings

logger = logging.getLogger(__name__)

# --- Hand connections for drawing ---
HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS

# --- Resolve the hand landmarker model path ---
_HAND_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "hand_landmarker.task",
)

# --- Load the trained ML model (once at import time) ---
model = None
try:
    with open(settings.MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    logger.info(
        "ML model loaded successfully from %s (type=%s, classes=%s, n_features=%s)",
        settings.MODEL_PATH,
        type(model).__name__,
        getattr(model, "classes_", "unknown"),
        getattr(model, "n_features_in_", "unknown"),
    )
except Exception as e:
    logger.error("Model not found at %s: %s", settings.MODEL_PATH, e)
    print(
        f"Model not found. Please ensure body_language.pkl is in the project directory: {e}"
    )

# --- Build feature column names matching the trained model ---
# The model's StandardScaler expects named columns: right_hand_0_x, right_hand_0_y, ...
# Generate them programmatically to match the training data format.
_FEATURE_COLUMNS = []
for hand in ("right_hand", "left_hand"):
    for i in range(21):
        for axis in ("x", "y", "z", "v"):
            _FEATURE_COLUMNS.append(f"{hand}_{i}_{axis}")
assert len(_FEATURE_COLUMNS) == 168, f"Expected 168 features, got {len(_FEATURE_COLUMNS)}"


def _draw_hand_landmarks_on_image(image, hand_landmarks_list):
    """Draw hand landmarks and connections on the image using OpenCV."""
    h, w, _ = image.shape

    for hand_landmarks in hand_landmarks_list:
        # Draw connections
        for connection in HAND_CONNECTIONS:
            start = hand_landmarks[connection.start]
            end = hand_landmarks[connection.end]
            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))
            cv2.line(image, start_point, end_point, (0, 255, 0), 2)

        # Draw landmarks
        for landmark in hand_landmarks:
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(image, (cx, cy), 4, (255, 0, 0), -1)

    return image


class SignLanguageDetector:
    """
    Sign language detection using MediaPipe HandLandmarker and a scikit-learn classifier.

    Extracts 168 features (84 per hand: 21 landmarks × 4 values [x, y, z, visibility]).
    Uses a stability threshold of 5 consecutive identical predictions to reduce noise.

    The original Flask code used mp.solutions.holistic which is unavailable in
    mediapipe 0.10.35 on Python 3.12. We use HandLandmarker (Tasks API) instead,
    which provides equivalent hand landmark detection with explicit handedness labels.

    Key compatibility note: The Tasks API's NormalizedLandmark has visibility=None
    by default for hand landmarks. The original Holistic API provided visibility
    values. We use 0.0 for visibility when not available, matching the zero-fill
    behavior used for missing hands in the training data.
    """

    def __init__(self):
        self.prev_prediction = ""
        self.stable_counter = 0
        self.STABILITY_THRESHOLD = 5

        # Initialize HandLandmarker with Tasks API
        if os.path.exists(_HAND_MODEL_PATH):
            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=_HAND_MODEL_PATH),
                running_mode=RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.hand_landmarker = HandLandmarker.create_from_options(options)
            logger.info("HandLandmarker initialized from %s", _HAND_MODEL_PATH)
        else:
            self.hand_landmarker = None
            logger.error(
                "hand_landmarker.task not found at %s. "
                "Download it from: https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
                _HAND_MODEL_PATH,
            )

    def detect_sign(self, frame):
        """Process a frame through the ML pipeline and return the annotated image."""
        if model is None or self.hand_landmarker is None:
            return frame, None

        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

        # Detect hands
        result = self.hand_landmarker.detect(mp_image)

        # Work on a copy of the frame for drawing
        image = frame.copy()

        # Draw landmarks on the image
        if result.hand_landmarks:
            _draw_hand_landmarks_on_image(image, result.hand_landmarks)

        stable_prediction = None

        try:
            if result.hand_landmarks:
                right_row = [0] * 84
                left_row = [0] * 84

                # Classify hands by handedness
                for i, (hand_landmarks, handedness) in enumerate(
                    zip(result.hand_landmarks, result.handedness)
                ):
                    # Extract landmarks: x, y, z, visibility
                    # The Tasks API returns visibility=None for hand landmarks,
                    # so we use 0.0 to match the training data's zero-fill for
                    # missing hands.
                    landmarks_flat = []
                    for lm in hand_landmarks:
                        x = lm.x if lm.x is not None and not np.isnan(lm.x) else 0.0
                        y = lm.y if lm.y is not None and not np.isnan(lm.y) else 0.0
                        z = lm.z if lm.z is not None and not np.isnan(lm.z) else 0.0
                        # visibility from Tasks API hand landmarks is typically None
                        vis = 0.0
                        if hasattr(lm, "visibility") and lm.visibility is not None:
                            vis = (
                                lm.visibility
                                if not np.isnan(lm.visibility)
                                else 0.0
                            )
                        elif hasattr(lm, "presence") and lm.presence is not None:
                            vis = (
                                lm.presence
                                if not np.isnan(lm.presence)
                                else 0.0
                            )
                        landmarks_flat.extend([x, y, z, vis])

                    hand_label = handedness[0].category_name.lower()

                    # Note: MediaPipe reports handedness from the camera's perspective
                    # which is mirrored. "Right" from camera = user's left hand.
                    # The original Flask code used Holistic which also uses camera
                    # perspective, so the mapping is consistent.
                    if hand_label == "right":
                        right_row = landmarks_flat[:84]
                    elif hand_label == "left":
                        left_row = landmarks_flat[:84]

                # Build the 168-feature vector (same order as training data)
                row = right_row + left_row
                # Replace any remaining NaN values with 0.0 as a safety net
                row = [0.0 if (v is None or np.isnan(v)) else v for v in row]
                X = pd.DataFrame([row], columns=_FEATURE_COLUMNS)
                prediction = model.predict(X)[0]

                # Optimized: call predict_proba only once (Flask called it twice)
                proba = model.predict_proba(X)[0]
                confidence = proba[np.argmax(proba)]

                if prediction == self.prev_prediction:
                    self.stable_counter += 1
                else:
                    self.stable_counter = 0
                    self.prev_prediction = prediction

                if self.stable_counter > self.STABILITY_THRESHOLD:
                    stable_prediction = prediction
                    cv2.rectangle(image, (10, 10), (400, 60), (0, 0, 0), -1)
                    cv2.putText(
                        image,
                        f"Sign: {prediction}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )

        except Exception as e:
            logger.error("Detection error: %s", e, exc_info=True)

        return image, stable_prediction


# Singleton detector instance (same as Flask's module-level instantiation)
detector = SignLanguageDetector()


# ---------------------------------------------------------------------------
# Producer/Consumer Camera Pipeline
# ---------------------------------------------------------------------------
# Architecture:
#   Camera Thread  →  latest_raw_frame   →  Inference Worker  →  latest_processed_frame
#                                                              →  current_prediction
#
# The MJPEG generator reads latest_processed_frame at ~30fps for streaming.
# The inference worker processes only the LATEST frame (skips stale frames).
# ---------------------------------------------------------------------------

# Process-level state (protected by _state_lock)
_state_lock = threading.Lock()
_camera = None
_detection_active = False
_current_prediction = ""

# Threading primitives
_camera_thread = None
_inference_thread = None
_stop_event = threading.Event()

# Shared frame buffers (protected by their own locks for fine-grained locking)
_raw_frame_lock = threading.Lock()
_raw_frame = None
_raw_frame_ready = threading.Event()

_processed_frame_lock = threading.Lock()
_processed_frame = None  # JPEG-encoded bytes, ready for MJPEG streaming
_processed_display_frame = None  # BGR numpy array for display overlay


def _camera_capture_loop():
    """
    Camera capture thread: reads frames continuously at full camera FPS.
    Always stores the latest frame, discarding older unprocessed frames.
    """
    global _raw_frame, _camera

    logger.info("Camera capture thread started")

    while not _stop_event.is_set():
        if _camera is None or not _camera.isOpened():
            time.sleep(0.01)
            continue

        success, frame = _camera.read()
        if not success:
            time.sleep(0.001)
            continue

        # Store the latest raw frame (overwrite any stale frame)
        with _raw_frame_lock:
            _raw_frame = frame

        # Signal that a new frame is available
        _raw_frame_ready.set()

    logger.info("Camera capture thread stopped")


def _inference_worker_loop():
    """
    Inference worker thread: processes the LATEST available frame.
    Skips stale frames to keep latency low.
    Produces both the annotated display frame and JPEG-encoded bytes.
    """
    global _processed_frame, _processed_display_frame, _current_prediction

    logger.info("Inference worker thread started")

    while not _stop_event.is_set():
        # Wait for a new frame (with timeout to check stop_event)
        if not _raw_frame_ready.wait(timeout=0.1):
            continue

        # Clear the event and grab the latest frame
        _raw_frame_ready.clear()
        with _raw_frame_lock:
            frame = _raw_frame
            if frame is None:
                continue
            # Copy to avoid race conditions
            frame = frame.copy()

        try:
            # Run detection pipeline
            annotated_frame, stable_prediction = detector.detect_sign(frame)

            # Update the current prediction if we got a stable one
            if stable_prediction is not None:
                _current_prediction = stable_prediction

            # Encode to JPEG for MJPEG streaming
            ret, buffer = cv2.imencode(
                ".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
            )
            if ret:
                with _processed_frame_lock:
                    _processed_frame = buffer.tobytes()
                    _processed_display_frame = annotated_frame

        except Exception as e:
            logger.error("Inference worker error: %s", e, exc_info=True)

    logger.info("Inference worker thread stopped")


def start_camera() -> tuple[bool, str]:
    """Start the camera and enable detection."""
    global _camera, _detection_active, _current_prediction
    global _camera_thread, _inference_thread
    global _raw_frame, _processed_frame, _processed_display_frame

    with _state_lock:
        # Prevent multiple starts
        if _detection_active and _camera is not None and _camera.isOpened():
            logger.warning("Detection already active, ignoring duplicate start")
            return True, "Detection already running"

        try:
            # Reset state
            _stop_event.clear()
            _raw_frame_ready.clear()
            _current_prediction = ""
            _raw_frame = None
            _processed_frame = None
            _processed_display_frame = None

            # Open camera
            _camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not _camera.isOpened():
                logger.error("Failed to open camera (device 0)")
                return False, "Failed to open camera"

            _camera.set(cv2.CAP_PROP_FRAME_WIDTH, settings.CAMERA_WIDTH)
            _camera.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.CAMERA_HEIGHT)

            actual_w = _camera.get(cv2.CAP_PROP_FRAME_WIDTH)
            actual_h = _camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
            logger.info(
                "Camera opened: requested=%dx%d, actual=%dx%d",
                settings.CAMERA_WIDTH,
                settings.CAMERA_HEIGHT,
                int(actual_w),
                int(actual_h),
            )

            _detection_active = True

            # Start camera capture thread
            _camera_thread = threading.Thread(
                target=_camera_capture_loop, daemon=True, name="camera-capture"
            )
            _camera_thread.start()

            # Start inference worker thread
            _inference_thread = threading.Thread(
                target=_inference_worker_loop, daemon=True, name="inference-worker"
            )
            _inference_thread.start()

            logger.info("Detection started: camera + inference threads running")
            return True, "Detection started"

        except Exception as e:
            logger.error("Failed to start camera: %s", e, exc_info=True)
            _detection_active = False
            if _camera is not None:
                _camera.release()
                _camera = None
            return False, str(e)


def stop_camera() -> tuple[bool, str]:
    """Stop the camera and disable detection."""
    global _camera, _detection_active, _current_prediction
    global _camera_thread, _inference_thread
    global _raw_frame, _processed_frame, _processed_display_frame

    with _state_lock:
        _detection_active = False

        # Signal threads to stop
        _stop_event.set()
        _raw_frame_ready.set()  # Unblock the inference worker if waiting

        # Wait for threads to finish (with timeout)
        if _camera_thread is not None and _camera_thread.is_alive():
            _camera_thread.join(timeout=3.0)
            if _camera_thread.is_alive():
                logger.warning("Camera thread did not stop within timeout")
        _camera_thread = None

        if _inference_thread is not None and _inference_thread.is_alive():
            _inference_thread.join(timeout=3.0)
            if _inference_thread.is_alive():
                logger.warning("Inference thread did not stop within timeout")
        _inference_thread = None

        # Release camera
        if _camera is not None:
            _camera.release()
            _camera = None

        # Clear frames
        _raw_frame = None
        _processed_frame = None
        _processed_display_frame = None
        _current_prediction = ""

        logger.info("Detection stopped: camera released, threads stopped")
        return True, "Detection stopped"


def generate_frames():
    """
    Generator that yields MJPEG frames for streaming.
    Reads the latest processed (annotated + JPEG-encoded) frame from
    the inference worker. Does NOT do any CPU-heavy work itself.

    Yields at ~30 FPS. If no processed frame is available yet, yields
    the raw camera frame as a fallback to keep the video stream alive.
    """
    logger.info("MJPEG stream started")

    while _detection_active:
        frame_bytes = None

        # Try to get the latest processed frame
        with _processed_frame_lock:
            if _processed_frame is not None:
                frame_bytes = _processed_frame

        # Fallback: if inference hasn't produced a frame yet, use raw frame
        if frame_bytes is None:
            with _raw_frame_lock:
                if _raw_frame is not None:
                    try:
                        ret, buffer = cv2.imencode(
                            ".jpg", _raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
                        )
                        if ret:
                            frame_bytes = buffer.tobytes()
                    except Exception:
                        pass

        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

        # Target ~30 FPS for the MJPEG stream
        time.sleep(settings.FRAME_DELAY)

    logger.info("MJPEG stream ended")


def get_current_prediction() -> str:
    """Return the current stable prediction."""
    return _current_prediction
