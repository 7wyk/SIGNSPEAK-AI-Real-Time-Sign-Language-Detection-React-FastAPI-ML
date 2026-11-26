"""
Pydantic models for API request/response validation.

All schemas preserve the exact API contracts expected by the React frontend, minus
the removed authentication endpoints.
"""

from pydantic import BaseModel, Field


# --- Health ---

class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    classes: int
    seq_len: int
    active_sessions: int
    version: str


# --- Detection session ---

class DetectionSessionResponse(BaseModel):
    """POST /detection/session - short-lived, single-use WebSocket ticket."""

    success: bool
    ticket: str
    expires_in: int
    ws_url: str
    buffer_size: int
    min_frames: int
    confidence_threshold: float
    max_frame_bytes: int


class SessionStatusResponse(BaseModel):
    active_sessions: int
    max_sessions: int
    accepting: bool


# --- Feedback ---

class FeedbackRequest(BaseModel):
    """POST /feedback request body."""

    feedback: str = Field(..., min_length=1, description="Feedback text content")


class FeedbackResponse(BaseModel):
    success: bool
    message: str


# --- Translation ---

class TranslationRequest(BaseModel):
    """POST /translate request body."""

    text: str = Field(..., min_length=1, description="Text to translate")
    language: str = Field(
        ..., min_length=1, description="Target language name (hindi, kannada, malayalam)"
    )


class TranslationResponse(BaseModel):
    success: bool
    translated_text: str | None = None
    original_text: str | None = None
    message: str | None = None
