"""
Shared ASL Transformer inference engine.

The checkpoint is loaded exactly once per process (at FastAPI startup) and shared
read-only between sessions. Inference runs on CPU with ``model.eval()`` and
``torch.inference_mode()``; a lock serialises forward passes so a burst of sessions
cannot oversubscribe the CPU on a small Render instance.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from .model import DEFAULT_CHECKPOINT, DEFAULT_LABEL_MAP, ModelConfig, SignTransformer, load_model

logger = logging.getLogger(__name__)

TOP_K = 5


class ASLInferenceEngine:
    """Loads the pretrained Transformer once and answers prediction requests."""

    def __init__(
        self,
        checkpoint_path: str | os.PathLike = DEFAULT_CHECKPOINT,
        label_map_path: str | os.PathLike = DEFAULT_LABEL_MAP,
        device: str = "cpu",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.label_map_path = Path(label_map_path)
        self.device = device

        started = time.perf_counter()
        self.model, self.config = load_model(
            self.checkpoint_path, self.label_map_path, device=device
        )
        self.model.eval()
        self._lock = threading.Lock()
        self.load_seconds = time.perf_counter() - started
        logger.info(
            "ASL Transformer loaded: %d classes, input_dim=%d, seq_len=%d (%.2fs)",
            self.config.n_classes,
            self.config.input_dim,
            self.config.seq_len,
            self.load_seconds,
        )

    # ------------------------------------------------------------------ info
    @property
    def class_names(self) -> list[str]:
        return self.config.classes

    @property
    def seq_len(self) -> int:
        return self.config.seq_len

    @property
    def n_features(self) -> int:
        return self.config.input_dim

    # ------------------------------------------------------------ prediction
    def predict(self, sequence: np.ndarray) -> list[tuple[str, float]]:
        """
        Run one forward pass on a ``(seq_len, 390)`` float32 array.

        Returns the top-5 ``(label, probability)`` pairs, highest first, using the
        checkpoint's own class order.
        """
        import torch

        expected = (self.config.seq_len, self.config.input_dim)
        if sequence.shape != expected:
            raise ValueError(f"Expected sequence shape {expected}, got {sequence.shape}")

        # Every frame zero means every timestep is "padding"; the encoder's masked
        # path cannot build a nested tensor from that, and there is no signal to
        # classify anyway (no landmarks at all).
        if not np.any(sequence):
            return []

        tensor = torch.from_numpy(np.ascontiguousarray(sequence, dtype=np.float32)).unsqueeze(0)
        tensor = tensor.to(self.device)

        with self._lock, torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            top_probs, top_idx = probs.topk(min(TOP_K, self.config.n_classes))

        return [
            (self.config.classes[int(idx)], float(prob))
            for idx, prob in zip(top_idx.tolist(), top_probs.tolist())
        ]


_engine: ASLInferenceEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> ASLInferenceEngine:
    """Return the process-wide engine, loading it on first use."""
    global _engine
    if _engine is None:
        from ...config import settings

        with _engine_lock:
            if _engine is None:
                _engine = ASLInferenceEngine(device=settings.ASL_DEVICE)
    return _engine


def is_loaded() -> bool:
    """True once the checkpoint has been loaded in this process."""
    return _engine is not None


def reset_engine() -> None:
    """Drop the cached engine (used by tests)."""
    global _engine
    with _engine_lock:
        _engine = None
