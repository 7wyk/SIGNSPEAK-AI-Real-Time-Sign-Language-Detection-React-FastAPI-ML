"""
Translation service (English -> Hindi / Kannada / Malayalam).

The previous implementation depended on ``googletrans==4.0.0rc1``, which pins
``httpx==0.13.3`` (2020) and ``h11==0.9.0``; that combination is incompatible with
modern Starlette/FastAPI tooling (including the test client) and is fragile in
production. This module keeps the same public contract but uses a modern ``httpx``
client against keyless public endpoints, with a fallback chain:

    1. translate.googleapis.com  (Google, free web endpoint)
    2. clients5.google.com       (same API, different host/limits)
    3. api.mymemory.translated.net (independent provider)

No API key or paid service is used. Results are cached in memory, requests are
concurrency-limited, and a 429 from one provider falls through to the next.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import OrderedDict

import httpx

from ..config import settings

logger = logging.getLogger(__name__)

# Language name -> ISO code (matches the frontend's SUPPORTED_LANGUAGES)
LANG_CODES = {
    "hindi": "hi",
    "kannada": "kn",
    "malayalam": "ml",
}

_GOOGLE_HOSTS = (
    "https://translate.googleapis.com",
    "https://clients5.google.com",
)
_MYMEMORY_URL = "https://api.mymemory.translated.net/get"
_CACHE_LIMIT = 256
_MAX_CONCURRENT_UPSTREAM = 2

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)

_client: httpx.AsyncClient | None = None
_cache: "OrderedDict[tuple[str, str], str]" = OrderedDict()
_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_UPSTREAM)


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=settings.TRANSLATION_TIMEOUT_SECONDS,
            headers={
                "User-Agent": _UA,
                "Accept": "application/json, text/plain, */*",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
    return _client


async def close_client() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _cache_get(key: tuple[str, str]) -> str | None:
    value = _cache.get(key)
    if value is not None:
        _cache.move_to_end(key)
    return value


def _cache_put(key: tuple[str, str], value: str) -> None:
    _cache[key] = value
    _cache.move_to_end(key)
    while len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)


def normalize_language(language: str) -> str | None:
    """Map a frontend language name (or ISO code) to a supported ISO code."""
    if not language:
        return None
    key = language.strip().lower()
    if key in LANG_CODES:
        return LANG_CODES[key]
    if key in LANG_CODES.values():
        return key
    return None


def _parse_google_response(payload: list) -> str:
    """Flatten the ``[[[translated, original, ...], ...], ...]`` response shape."""
    try:
        segments = payload[0]
    except (IndexError, TypeError) as exc:
        raise ValueError("Unexpected translation response") from exc

    parts = [segment[0] for segment in segments if segment and segment[0]]
    return "".join(parts).strip()


# --------------------------------------------------------------------- providers

async def _google_translate(client: httpx.AsyncClient, text: str, target: str, host: str) -> str:
    response = await client.get(
        f"{host}/translate_a/single",
        params={"client": "gtx", "sl": "en", "tl": target, "dt": "t", "q": text},
    )
    response.raise_for_status()
    return _parse_google_response(json.loads(response.text))


async def _mymemory_translate(client: httpx.AsyncClient, text: str, target: str) -> str:
    response = await client.get(
        _MYMEMORY_URL, params={"q": text, "langpair": f"en|{target}"}
    )
    response.raise_for_status()
    data = response.json()
    if int(data.get("responseStatus", 0)) != 200:
        raise ValueError(data.get("responseDetails") or "MyMemory error")
    return ((data.get("responseData") or {}).get("translatedText") or "").strip()


async def _try_provider(coro_factory) -> str:
    """Run one provider, retrying once if it is rate limited."""
    for attempt in range(2):
        try:
            return await coro_factory()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 429 and attempt == 0:
                await asyncio.sleep(0.75)
                continue
            raise
    raise RuntimeError("unreachable")


# ------------------------------------------------------------------- public API

async def translate_text(text: str, target_lang: str) -> tuple[bool, str, str]:
    """
    Translate ``text`` into ``target_lang``.

    Returns ``(success, translated_text_or_error_message, original_text)`` - the same
    contract the previous googletrans-based service exposed to the route.
    """
    clean = text.strip()
    if not clean:
        return False, "Text to translate is empty", text

    target_code = normalize_language(target_lang)
    if target_code is None:
        return False, f"Unsupported language: {target_lang}", text

    if len(clean) > settings.MAX_TRANSLATE_CHARS:
        clean = clean[: settings.MAX_TRANSLATE_CHARS]

    cache_key = (clean, target_code)
    cached = _cache_get(cache_key)
    if cached is not None:
        return True, cached, clean

    client = _get_client()

    async with _semaphore:
        for host in _GOOGLE_HOSTS:
            try:
                translated = await _try_provider(
                    lambda host=host: _google_translate(client, clean, target_code, host)
                )
                if translated:
                    _cache_put(cache_key, translated)
                    logger.info("Translated %d chars to %s via %s", len(clean), target_code, host)
                    return True, translated, clean
            except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
                logger.warning("Google translate failed on %s: %s", host, exc)

        try:
            translated = await _try_provider(
                lambda: _mymemory_translate(client, clean, target_code)
            )
            if translated:
                _cache_put(cache_key, translated)
                logger.info("Translated %d chars to %s via MyMemory", len(clean), target_code)
                return True, translated, clean
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Fallback translation failed: %s", exc)

    return False, "Translation service is temporarily unavailable", clean
