"""
SignSpeak AI - FastAPI backend.

250-class ASL recognition with a pretrained Transformer. The browser captures webcam
frames and streams them over a WebSocket; the backend extracts MediaPipe landmarks,
runs the model and streams back stable predictions. There is no authentication, no
server-side webcam and no user database.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .ml.asl_transformer import inference
from .routes import detection, feedback, translation
from .schemas import HealthResponse
from .services import translation_service

VERSION = "3.0.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the Transformer checkpoint once, at startup."""
    import asyncio

    logger.info("SignSpeak AI backend starting (version %s)", VERSION)
    logger.info("CORS origins: %s", settings.cors_origins_list)
    logger.info("Model dir: %s", settings.ASL_MODEL_DIR)
    logger.info("MediaPipe dir: %s", settings.MEDIAPIPE_MODEL_DIR)

    try:
        await asyncio.to_thread(inference.get_engine)
        logger.info("ASL Transformer ready")
    except Exception:
        # The API still starts so /health can report the failure instead of the
        # whole service crashing on a missing asset.
        logger.exception("Failed to load the ASL Transformer checkpoint")

    yield

    logger.info("SignSpeak AI backend shutting down")
    await translation_service.close_client()


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Real-time 250-class ASL sign recognition and multilingual translation. "
        "The browser captures webcam frames; the backend runs MediaPipe landmark "
        "extraction and a pretrained Transformer. Public API - no authentication."
    ),
    version=VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

app.include_router(detection.router)
app.include_router(translation.router)
app.include_router(feedback.router)


@app.get("/", summary="API root", tags=["General"])
async def root():
    return {
        "message": "SignSpeak AI API",
        "version": VERSION,
        "framework": "FastAPI",
        "docs": "/docs",
        "health": "/health",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Reports service status, whether the model is loaded and session usage.",
    tags=["General"],
)
async def health():
    engine = inference._engine  # noqa: SLF001 - read-only status probe
    return HealthResponse(
        status="ok",
        model_loaded=inference.is_loaded(),
        classes=engine.config.n_classes if engine is not None else 0,
        seq_len=engine.seq_len if engine is not None else 0,
        active_sessions=detection.registry.active,
        version=VERSION,
    )
