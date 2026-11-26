"""
390-dimension per-frame feature extraction.

This is a direct port of ``extract_frame_features`` from the upstream
``src/live_demo_transformer.py``; the ordering must not change or the pretrained
checkpoint will receive features it was never trained on:

    [ left hand  21 landmarks x (x, y, z) ]  63
    [ right hand 21 landmarks x (x, y, z) ]  63
    [ face      76 selected landmarks x3 ] 228
    [ pose      12 selected landmarks x3 ]  36
    -------------------------------------------
                                            390

Missing detections are zero-filled in place. As in the original demo, the frame is
mirrored horizontally (``cv2.flip(frame, 1)``) before the detectors run, because the
model was trained/evaluated on mirrored webcam frames. MediaPipe handedness labels
are used as reported (same as the original implementation).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Face landmark indices (identical to preprocess_kaggle.py / live_demo_transformer.py)
FACE_INDICES = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
    95, 88, 178, 87, 14, 317, 402, 318, 324,
    1, 2, 98, 327, 4, 5, 195, 197,
    33, 7, 163, 144, 145, 153, 154, 155, 133,
    362, 382, 381, 380, 374, 373, 390, 249, 263,
    46, 53, 52, 65, 55, 276, 283, 282, 295, 285,
]

POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27]

HAND_FEATURES = 21 * 3 * 2
FACE_FEATURES = len(FACE_INDICES) * 3
POSE_FEATURES = len(POSE_INDICES) * 3
N_FEATURES = HAND_FEATURES + FACE_FEATURES + POSE_FEATURES  # 390

assert len(FACE_INDICES) == 76, "Face index list must contain 76 landmarks"
assert N_FEATURES == 390, "Feature vector must be 390-dimensional"


class LandmarkExtractor:
    """
    Owns one set of MediaPipe hand/face/pose detectors.

    MediaPipe task graphs are stateful, so every detection session instantiates its
    own extractor. Frames are processed in IMAGE mode, exactly like the upstream demo
    (which left ``running_mode`` at its default).
    """

    def __init__(self, model_dir: str | os.PathLike, num_threads: int | None = None):
        # Imported lazily so the rest of the app (and tests) can import this module
        # without paying MediaPipe's import cost.
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_dir = Path(model_dir)
        hand_path = model_dir / "hand_landmarker.task"
        face_path = model_dir / "face_landmarker.task"
        pose_path = model_dir / "pose_landmarker.task"

        if not hand_path.exists():
            raise FileNotFoundError(f"hand_landmarker.task not found in {model_dir}")

        self.hand_detector = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(hand_path)),
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )

        # Face and pose are optional in the original script (zeros when missing);
        # they ship with this project, so they are loaded when present.
        self.face_detector = None
        if face_path.exists():
            self.face_detector = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(face_path)),
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                )
            )
        else:
            logger.warning("face_landmarker.task missing in %s; face features will be zeros", model_dir)

        self.pose_detector = None
        if pose_path.exists():
            self.pose_detector = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(pose_path)),
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                )
            )
        else:
            logger.warning("pose_landmarker.task missing in %s; pose features will be zeros", model_dir)

    # ------------------------------------------------------------------ helpers
    def close(self) -> None:
        for name in ("hand_detector", "face_detector", "pose_detector"):
            detector = getattr(self, name, None)
            if detector is not None:
                try:
                    detector.close()
                except Exception:  # pragma: no cover - best effort cleanup
                    pass
                setattr(self, name, None)

    def __enter__(self) -> "LandmarkExtractor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------- extraction
    def extract(self, rgb_frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Extract the 390-dim feature vector from an RGB frame.

        Returns ``(features, hand_detected)``. ``rgb_frame`` must already be mirrored
        if mirroring is desired (see ``DetectionSession``).
        """
        features = np.zeros(N_FEATURES, dtype=np.float32)
        pos = 0

        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame)
        )

        # --- Hands: left slot then right slot (63 features each) ---
        hand_result = self.hand_detector.detect(mp_image)
        left_hand = None
        right_hand = None

        if hand_result.hand_landmarks and hand_result.handedness:
            for i, handedness in enumerate(hand_result.handedness):
                label = handedness[0].category_name
                if label == "Left" and left_hand is None:
                    left_hand = hand_result.hand_landmarks[i]
                elif label == "Right" and right_hand is None:
                    right_hand = hand_result.hand_landmarks[i]

        for hand in (left_hand, right_hand):
            if hand:
                for lm in hand:
                    features[pos] = lm.x
                    features[pos + 1] = lm.y
                    features[pos + 2] = lm.z
                    pos += 3
            else:
                pos += 63

        # --- Face: 76 selected landmarks (228 features) ---
        if self.face_detector is not None:
            face_result = self.face_detector.detect(mp_image)
            if face_result.face_landmarks:
                face_lm = face_result.face_landmarks[0]
                for idx in FACE_INDICES:
                    if idx < len(face_lm):
                        features[pos] = face_lm[idx].x
                        features[pos + 1] = face_lm[idx].y
                        features[pos + 2] = face_lm[idx].z
                    pos += 3
            else:
                pos += FACE_FEATURES
        else:
            pos += FACE_FEATURES

        # --- Pose: 12 selected landmarks (36 features) ---
        if self.pose_detector is not None:
            pose_result = self.pose_detector.detect(mp_image)
            if pose_result.pose_landmarks:
                pose_lm = pose_result.pose_landmarks[0]
                for idx in POSE_INDICES:
                    if idx < len(pose_lm):
                        features[pos] = pose_lm[idx].x
                        features[pos + 1] = pose_lm[idx].y
                        features[pos + 2] = pose_lm[idx].z
                    pos += 3
            else:
                pos += POSE_FEATURES
        else:
            pos += POSE_FEATURES

        return features, (left_hand is not None or right_hand is not None)
