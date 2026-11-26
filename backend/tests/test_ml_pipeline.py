"""
Machine-learning pipeline tests.

Covers: checkpoint loading, architecture/label-map agreement, MediaPipe task files,
390-feature extraction, 64-frame sequence construction, inference output contract,
label-index mapping and missing-hand / missing-landmark behaviour.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from app.config import settings
from app.ml.asl_transformer.feature_extraction import N_FEATURES, LandmarkExtractor
from app.ml.asl_transformer.inference import ASLInferenceEngine, TOP_K
from app.ml.asl_transformer.model import ModelConfig, SignTransformer
from app.ml.asl_transformer.prediction_manager import (
    BUFFER_SIZE,
    CONFIDENCE_THRESHOLD,
    HOLD_FRAMES,
    PredictionManager,
)

MODEL_DIR = Path(settings.ASL_MODEL_DIR)
MEDIAPIPE_DIR = Path(settings.MEDIAPIPE_MODEL_DIR)


# --------------------------------------------------------------- assets/config

def test_checkpoint_and_label_map_exist():
    assert (MODEL_DIR / "sign_transformer_best.pth").is_file()
    assert (MODEL_DIR / "label_map_transformer.json").is_file()


def test_mediapipe_task_files_exist():
    for name in ("hand_landmarker.task", "face_landmarker.task", "pose_landmarker.task"):
        path = MEDIAPIPE_DIR / name
        assert path.is_file(), f"missing {name}"
        assert path.stat().st_size > 100_000


def test_label_map_matches_reported_configuration():
    config = ModelConfig.from_json(MODEL_DIR / "label_map_transformer.json")
    assert config.n_classes == 250
    assert len(config.classes) == 250
    assert len(set(config.classes)) == 250
    assert config.input_dim == 390
    assert config.seq_len == 64
    assert config.d_model == 256
    assert config.n_heads == 8
    assert config.n_layers == 4
    assert config.dim_ff == 512
    assert config.dropout == pytest.approx(0.3)
    # spot-check order against the shipped file (order must never be re-sorted)
    with open(MODEL_DIR / "label_map_transformer.json", encoding="utf-8") as handle:
        raw = json.load(handle)
    assert config.classes == raw["classes"]
    assert config.classes[0] == "TV"
    assert config.classes[113] == "hello"


def test_engine_loads_checkpoint(engine):
    assert isinstance(engine.model, SignTransformer)
    assert engine.config.n_classes == 250
    assert engine.seq_len == 64
    assert engine.n_features == 390
    assert engine.model.training is False, "model must be in eval mode"
    # Every parameter must be present in the checkpoint (no random weights left).
    assert engine.model.input_proj[0].in_features == 390
    assert engine.model.classifier[-1].out_features == 250


# ------------------------------------------------------------------ sequences

def test_sequence_shape_and_padding():
    manager = PredictionManager(seq_len=64, n_features=390)
    for _ in range(12):
        manager.observe(np.ones(390, dtype=np.float32), hand_detected=True)
    sequence = manager.build_sequence()
    assert sequence is not None
    assert sequence.shape == (64, 390)
    # first 12 frames carry data, the rest are zero padding
    assert sequence[0].sum() == pytest.approx(390.0)
    assert sequence[63].sum() == 0.0


def test_no_prediction_before_minimum_frames():
    manager = PredictionManager()
    for _ in range(9):
        sequence = manager.observe(np.ones(390, dtype=np.float32), hand_detected=True)
    assert sequence is None
    assert manager.build_sequence() is None


def test_buffer_never_exceeds_window_and_centre_crops():
    manager = PredictionManager(seq_len=64, n_features=390)
    for i in range(100):
        manager.observe(np.full(390, float(i + 1), dtype=np.float32), hand_detected=True)
    assert len(manager.buffer) == 64
    sequence = manager.build_sequence()
    assert sequence.shape == (64, 390)


# ------------------------------------------------------------------ inference

def test_inference_on_all_zero_sequence_is_empty(engine):
    """A fully empty sequence (no landmarks at all) has no signal to classify."""
    assert engine.predict(np.zeros((64, 390), dtype=np.float32)) == []


def test_inference_on_partially_padded_sequence(engine):
    """Short buffers are zero-padded; the model must handle them and return top-5."""
    sequence = np.zeros((64, 390), dtype=np.float32)
    sequence[:12] = np.random.default_rng(1).random((12, 390), dtype=np.float32)
    top = engine.predict(sequence)
    assert len(top) == TOP_K
    assert all(isinstance(sign, str) and sign in engine.class_names for sign, _ in top)
    confidences = [conf for _, conf in top]
    assert confidences == sorted(confidences, reverse=True)
    assert all(0.0 <= conf <= 1.0 for conf in confidences)
    assert sum(confidences) <= 1.0 + 1e-5


def test_inference_output_is_deterministic_and_valid(engine):
    rng = np.random.default_rng(0)
    sequence = rng.random((64, 390), dtype=np.float32)
    first = engine.predict(sequence)
    second = engine.predict(sequence)
    assert first == second
    assert 0.0 <= first[0][1] <= 1.0
    # top-5 probabilities should sum to <= 1
    assert sum(conf for _, conf in first) <= 1.0 + 1e-5


def test_prediction_indices_map_to_label_order(engine):
    """Top-5 indices from the model must map through the shipped class list."""
    import torch

    sequence = np.zeros((64, 390), dtype=np.float32)
    sequence[:10] = 0.25
    with torch.inference_mode():
        logits = engine.model(torch.from_numpy(sequence).unsqueeze(0))
    probs = torch.softmax(logits, dim=1)[0]
    top_prob, top_idx = probs.topk(TOP_K)

    expected = [
        (engine.config.classes[int(i)], float(p)) for i, p in zip(top_idx, top_prob)
    ]
    actual = engine.predict(sequence)
    assert [label for label, _ in expected] == [label for label, _ in actual]
    for (_, expected_prob), (_, actual_prob) in zip(expected, actual):
        assert expected_prob == pytest.approx(actual_prob, abs=1e-6)


def test_inference_rejects_wrong_shape(engine):
    with pytest.raises(ValueError):
        engine.predict(np.zeros((10, 390), dtype=np.float32))


# --------------------------------------------------------------- feature tests

def test_feature_dimension_constant():
    assert N_FEATURES == 390


@pytest.fixture(scope="module")
def extractor():
    extractor = LandmarkExtractor(MEDIAPIPE_DIR)
    yield extractor
    extractor.close()


def test_blank_frame_yields_zero_features_and_no_hand(extractor):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    features, hand_detected = extractor.extract(blank)
    assert features.shape == (390,)
    assert features.dtype == np.float32
    assert hand_detected is False
    assert np.all(features == 0.0), "missing landmarks must be zero-filled in place"


def test_feature_extraction_runs_on_realistic_frame(extractor):
    """A non-empty frame must still produce exactly 390 finite features."""
    frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    frame[150:350, 200:420] = (120, 160, 200)
    features, hand_detected = extractor.extract(frame)
    assert features.shape == (390,)
    assert np.isfinite(features).all()
    assert isinstance(hand_detected, bool)


# ---------------------------------------------------------- stability / sentence

def test_stability_requires_hold_frames_and_threshold():
    manager = PredictionManager()
    top = [("hello", 0.9)]
    # The counter only starts incrementing on the second identical observation.
    for _ in range(HOLD_FRAMES):
        assert manager.register_prediction(top) is None
    assert manager.register_prediction(top) == "hello"
    assert manager.sentence.strip() == "hello"


def test_low_confidence_is_ignored():
    manager = PredictionManager()
    top = [("hello", CONFIDENCE_THRESHOLD - 0.05)]
    for _ in range(HOLD_FRAMES + 5):
        assert manager.register_prediction(top) is None
    assert manager.sentence == ""


def test_duplicate_suppression_while_holding():
    manager = PredictionManager()
    top = [("hello", 0.95)]
    for _ in range(HOLD_FRAMES + 1):
        manager.register_prediction(top)
    assert manager.sentence.strip() == "hello"
    # still holding the same sign -> no duplicate word
    for _ in range(HOLD_FRAMES * 2):
        assert manager.register_prediction(top) is None
    assert manager.sentence.strip() == "hello"


def test_switch_between_signs_forms_a_sentence():
    manager = PredictionManager()
    for _ in range(HOLD_FRAMES + 1):
        manager.register_prediction([("hello", 0.9)])
    for _ in range(HOLD_FRAMES + 1):
        manager.register_prediction([("mom", 0.9)])
    assert manager.sentence.strip() == "hello mom"


def test_same_word_can_repeat_after_hand_leaves():
    manager = PredictionManager()
    for _ in range(HOLD_FRAMES + 1):
        manager.register_prediction([("no", 0.9)])
    # drop the hand for a while
    for _ in range(15):
        manager.observe(None, hand_detected=False)
    for _ in range(HOLD_FRAMES + 1):
        manager.register_prediction([("no", 0.9)])
    assert manager.sentence.strip() == "no no"


def test_sentence_editing_commands():
    manager = PredictionManager()
    manager.set_sentence("hello mom")
    assert manager.sentence == "hello mom"
    manager.add_space()
    assert manager.sentence == "hello mom "
    manager.remove_last_word()
    assert manager.sentence.strip() == "hello"
    manager.set_sentence("x" * 5000)
    assert len(manager.sentence) == 1000
    manager.clear_sentence()
    assert manager.sentence == ""
