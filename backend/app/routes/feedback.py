"""
Feedback route: /feedback (public, no authentication).
"""

import logging

from fastapi import APIRouter

from ..config import settings
from ..schemas import FeedbackRequest, FeedbackResponse
from ..services import feedback_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Feedback"])


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Submit user feedback",
    description=(
        "Submit feedback, feature requests, bug reports, or suggestions. "
        f"Limited to {settings.MAX_FEEDBACK_CHARS} characters."
    ),
)
async def submit_feedback(request: FeedbackRequest):
    """Store public feedback. Input is validated and size-limited."""
    text = request.feedback.strip()
    if not text:
        return FeedbackResponse(success=False, message="Feedback cannot be empty")
    if len(text) > settings.MAX_FEEDBACK_CHARS:
        return FeedbackResponse(
            success=False,
            message=f"Feedback must be at most {settings.MAX_FEEDBACK_CHARS} characters",
        )

    try:
        feedback_service.add_feedback(text)
    except Exception:
        logger.exception("Failed to store feedback")
        return FeedbackResponse(success=False, message="Failed to save feedback")

    return FeedbackResponse(success=True, message="Feedback submitted successfully")
