"""
Per-session prediction state: sequence buffering, stabilisation and sentence
accumulation.

The stabilisation parameters and the frame-buffer behaviour are taken from the
original ``live_demo_transformer.py``:

    BUFFER_SIZE = 64           # sliding window kept in memory
    HOLD_FRAMES = 25           # frames a label must stay on top before it is accepted
    CONFIDENCE_THRESHOLD = 0.3 # lower threshold because there are 250 classes
    predictions start once >= 10 frames are available (zero padded to 64)

One deliberate refinement: ``last_added`` is cleared when the hand leaves the frame
for a while. Without it the original demo could never emit the same word twice
(e.g. "no no"), because the guard survived the whole session.

NOTE: joining isolated ASL sign labels is *not* a grammatical ASL-to-English
translation. It is a practical word-accumulation helper for a demo application.
"""

from __future__ import annotations

import numpy as np

BUFFER_SIZE = 64
HOLD_FRAMES = 25
CONFIDENCE_THRESHOLD = 0.3
MIN_FRAMES_FOR_PREDICTION = 10
NO_HAND_FRAMES_TO_RECYCLE = 10
MAX_SENTENCE_CHARS = 1000
TOP_K = 5


class PredictionManager:
    """Mutable per-session recognition state (never shared between sessions)."""

    def __init__(
        self,
        seq_len: int = BUFFER_SIZE,
        n_features: int = 390,
        class_names: list[str] | None = None,
    ):
        self.seq_len = seq_len
        self.n_features = n_features
        self.class_names = class_names
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Reset the frame buffer and stability counters (keeps the sentence)."""
        self.buffer: list[np.ndarray] = []
        self.stable_count = 0
        self.last_pred: str | None = None
        self.last_added: str | None = None
        self.no_hand_frames = 0
        self.sentence = ""
        self.frames_seen = 0
        self.predictions_made = 0

    def clear(self) -> None:
        """Full reset including the accumulated sentence."""
        self.reset()

    def clear_sentence(self) -> None:
        self.sentence = ""
        self.last_added = None

    def set_sentence(self, text: str) -> str:
        self.sentence = (text or "")[:MAX_SENTENCE_CHARS]
        return self.sentence

    def add_space(self) -> str:
        if self.sentence and not self.sentence.endswith(" "):
            self.sentence = (self.sentence + " ")[:MAX_SENTENCE_CHARS]
        return self.sentence

    def remove_last_word(self) -> str:
        words = self.sentence.strip().split()
        self.sentence = (" ".join(words[:-1]) + (" " if words[:-1] else ""))[:MAX_SENTENCE_CHARS]
        self.last_added = None
        return self.sentence

    # ------------------------------------------------------------- sequencing
    def build_sequence(self) -> np.ndarray | None:
        """
        Prepare the Transformer input exactly like the original demo: zero-pad a
        short buffer at the end, centre-crop a long one, always ``(seq_len, 390)``.
        """
        if len(self.buffer) < MIN_FRAMES_FOR_PREDICTION:
            return None

        buf = np.asarray(self.buffer, dtype=np.float32)
        n = buf.shape[0]
        if n < self.seq_len:
            pad = np.zeros((self.seq_len - n, self.n_features), dtype=np.float32)
            buf = np.concatenate([buf, pad], axis=0)
        elif n > self.seq_len:
            start = (n - self.seq_len) // 2
            buf = buf[start : start + self.seq_len]
        return buf

    # ------------------------------------------------------------- main entry
    def observe(self, features: np.ndarray | None, hand_detected: bool) -> np.ndarray | None:
        """
        Feed one processed frame.

        Returns the sequence to classify, or ``None`` when no inference should run
        for this frame (buffer still too short, or no hand in the frame).
        """
        self.frames_seen += 1

        if not hand_detected:
            self.no_hand_frames += 1
            if self.buffer:
                # Original behaviour: release the oldest frames gradually.
                self.buffer = self.buffer[max(0, len(self.buffer) - 5) :]
            self.stable_count = 0
            self.last_pred = None
            if self.no_hand_frames >= NO_HAND_FRAMES_TO_RECYCLE:
                self.last_added = None
            return None

        self.no_hand_frames = 0
        self.buffer.append(np.asarray(features, dtype=np.float32))
        if len(self.buffer) > self.seq_len:
            self.buffer = self.buffer[-self.seq_len :]

        sequence = self.build_sequence()
        if sequence is None:
            return None

        self.predictions_made += 1
        return sequence

    def register_prediction(self, top: list[tuple[str, float]]) -> str | None:
        """
        Apply the original stability rule to a top-5 result.

        Returns the word when it should be appended to the sentence.
        """
        if not top:
            return None

        best_sign, best_conf = top[0]
        if best_conf <= CONFIDENCE_THRESHOLD:
            return None

        if best_sign == self.last_pred:
            self.stable_count += 1
        else:
            self.stable_count = 0
            self.last_pred = best_sign

        if self.stable_count >= HOLD_FRAMES and best_sign != self.last_added:
            self.sentence = (self.sentence + best_sign + " ")[:MAX_SENTENCE_CHARS]
            self.last_added = best_sign
            self.stable_count = 0
            return best_sign
        return None

    # ------------------------------------------------------------- diagnostics
    @property
    def buffer_fill(self) -> float:
        return min(len(self.buffer) / self.seq_len, 1.0)

    def status(self, hand_detected: bool, has_prediction: bool) -> str:
        if not hand_detected:
            return "no_hand"
        if not has_prediction:
            return "buffering"
        return "predicting"
