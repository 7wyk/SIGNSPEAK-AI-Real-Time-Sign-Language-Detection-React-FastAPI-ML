"""Shared pytest fixtures for the SignSpeak AI backend."""

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture(scope="session")
def app_module():
    """Import the app once (this loads the Transformer via lifespan)."""
    from app.main import app

    return app


@pytest.fixture(scope="session")
def client(app_module):
    """TestClient with lifespan enabled so the model is loaded exactly once."""
    from fastapi.testclient import TestClient

    with TestClient(app_module) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def engine():
    from app.ml.asl_transformer.inference import get_engine

    return get_engine()
