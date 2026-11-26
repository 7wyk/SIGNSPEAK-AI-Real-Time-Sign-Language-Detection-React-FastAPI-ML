"""
Translation route: /translate.
"""

import logging

from fastapi import APIRouter

from ..schemas import TranslationRequest, TranslationResponse
from ..services import translation_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Translation"])


@router.post(
    "/translate",
    response_model=TranslationResponse,
    summary="Translate accumulated sign text",
    description="Translate English sign text to Hindi, Kannada, or Malayalam.",
)
async def translate(request: TranslationRequest):
    """Translate text to the specified language (no authentication required)."""
    success, result, original = await translation_service.translate_text(
        request.text, request.language
    )

    if success:
        return TranslationResponse(
            success=True,
            translated_text=result,
            original_text=original,
        )
    return TranslationResponse(success=False, message=result, original_text=original)
