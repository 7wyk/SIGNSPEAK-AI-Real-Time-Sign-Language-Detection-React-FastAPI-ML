"""
Application configuration.

All values can be overridden with environment variables (Render dashboard, local
.env). Authentication settings were removed with the auth system; the remaining
settings describe CORS, model assets, request limits and translation.
"""

import os
from pathlib import Path

from pydantic_settings import BaseSettings

# backend/ (config.py lives in backend/app/)
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env."""

    # --- App ---
    APP_NAME: str = "SignSpeak AI"
    ENVIRONMENT: str = "development"

    # --- CORS: comma separated list of allowed frontend origins ---
    CORS_ORIGINS: str = (
        "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,"
        "http://127.0.0.1:5173"
    )

    # --- Model assets ---
    ASL_MODEL_DIR: str = str(BASE_DIR / "app" / "ml" / "asl_transformer")
    MEDIAPIPE_MODEL_DIR: str = str(BASE_DIR / "mediapipe")
    ASL_CHECKPOINT: str = "sign_transformer_best.pth"
    ASL_LABEL_MAP: str = "label_map_transformer.json"
    ASL_DEVICE: str = "cpu"

    # Mirror incoming frames horizontally before landmark extraction.
    # Matches cv2.flip(frame, 1) in the original live demo.
    FLIP_FRAMES: bool = True

    # --- Feedback storage ---
    FEEDBACK_FILE: str = str(BASE_DIR / "feedback.json")

    # --- Detection session limits ---
    MAX_CONCURRENT_SESSIONS: int = 4
    SESSION_TICKET_TTL_SECONDS: int = 60
    SESSION_MAX_SECONDS: int = 900
    MAX_FRAME_BYTES: int = 400_000
    MIN_FRAME_INTERVAL_MS: int = 40

    # --- Input validation ---
    MAX_FEEDBACK_CHARS: int = 2000
    MAX_TRANSLATE_CHARS: int = 500
    TRANSLATION_TIMEOUT_SECONDS: float = 8.0

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.ASL_MODEL_DIR) / self.ASL_CHECKPOINT

    @property
    def label_map_path(self) -> Path:
        return Path(self.ASL_MODEL_DIR) / self.ASL_LABEL_MAP

    model_config = {
        "env_file": str(BASE_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
