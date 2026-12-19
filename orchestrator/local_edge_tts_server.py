"""Local Free Edge-TTS FastAPI Server (:8002) for AI Livestream MVP.

Matches the exact API contract expected by `orchestrator/llm_responder.py`:
- `GET /health`
- `POST /speak_vn` (`{"sessionid": ..., "text": str, "interrupt": bool}`)
  -> Synthesizes Vietnamese audio (Edge-TTS `vi-VN-HoaiMyNeural` with macOS `say` fallback),
     converts to 16kHz mono PCM16 WAV via `ffmpeg`, and forwards multipart `file` + `sessionid`
     to `{COLAB_LIVETALKING_URL}/humanaudio` so the LiveTalking avatar speaks & lip-syncs!
- `POST /tts` (direct audio bytes endpoint)

Run:
    .venv/bin/uvicorn orchestrator.local_edge_tts_server:app --host 127.0.0.1 --port 8002
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import tempfile
import time
from typing import Any, Optional, Union

import edge_tts
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, field_validator

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

logger = logging.getLogger("orchestrator.local_edge_tts_server")
DEFAULT_VOICE = os.getenv("EDGE_TTS_VOICE", "vi-VN-HoaiMyNeural")
EDGE_TTS_TIMEOUT_SEC = 12.0
EDGE_TTS_PROSODY_BUDGET_SEC = 16.5
EDGE_TTS_TOTAL_BUDGET_SEC = 27.5
EDGE_TTS_INNER_MAX_RETRIES = 1
EDGE_TTS_INNER_RETRY_DELAY = 0.2

# Probe findings on edge-tts 7.4.2 (`vi-VN-HoaiMyNeural` / `vi-VN-NamMinhNeural`):
# `mkssml()` always emits `<prosody pitch=... rate=... volume=...>`, and cold uncached
# requests intermittently drop at ~2.6-3.0s with ConnectionClosedBeforeAudio (1006)
# regardless of prosody kwargs (even raw SSML with no <prosody> tag drops similarly).
# Omitting no-op "+0%" / "+0Hz" kwargs keeps requests minimal; retrying across more
# WebSocket attempts + a plain-default prosody retry before `macos-say-fallback`
# avoids unnecessary fallback while staying inside llm_responder's 30s HTTP timeout.
EMOTION_PROSODY_MAP: dict[str, dict[str, str]] = {
    "neutral": {"rate": "+4%", "pitch": "+2Hz"},
    "happy": {"rate": "+7%", "pitch": "+4Hz", "volume": "+2%"},
    "excited": {"rate": "+12%", "pitch": "+6Hz", "volume": "+5%"},
    "empathetic": {"rate": "-5%", "pitch": "-2Hz"},
    "confident": {"rate": "+5%", "pitch": "+1Hz", "volume": "+3%"},
    "friendly": {"rate": "+6%", "pitch": "+3Hz", "volume": "+1%"},
    "warm": {"rate": "+2%", "pitch": "+1Hz"},
}


def resolve_emotion_prosody(emotion: Optional[str]) -> tuple[str, dict[str, str]]:
    """Map an emotion label to Edge-TTS prosody kwargs (omitting no-op defaults)."""
    key = (emotion or "neutral").strip().lower()
    if key not in EMOTION_PROSODY_MAP:
        key = "neutral"
    return key, dict(EMOTION_PROSODY_MAP[key])


def _filter_prosody_kwargs(
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
) -> dict[str, str]:
    """Return only non-default Edge-TTS prosody kwargs to pass to Communicate()."""
    kwargs: dict[str, str] = {}
    if rate is not None and rate != "+0%":
        kwargs["rate"] = rate
    if pitch is not None and pitch != "+0Hz":
        kwargs["pitch"] = pitch
    if volume is not None and volume != "+0%":
        kwargs["volume"] = volume
    return kwargs

app = FastAPI(title="AI Livestream MVP — Local Edge-TTS Server", version="0.2.0")

SessionId = Union[str, int]


class SpeakVnRequest(BaseModel):
    sessionid: SessionId = 0
    text: str
    interrupt: bool = False
    voice: Optional[str] = None
    emotion: str = "neutral"
    livetalking_url: Optional[str] = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned


async def _synthesize_edge_once(
    text: str,
    voice: str,
    *,
    rate: Optional[str] = None,
    pitch: Optional[str] = None,
    volume: Optional[str] = None,
    max_retries: int = EDGE_TTS_INNER_MAX_RETRIES,
    retry_delay: float = EDGE_TTS_INNER_RETRY_DELAY,
) -> bytes:
    prosody_kwargs = _filter_prosody_kwargs(rate=rate, pitch=pitch, volume=volume)
    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        max_retries=max_retries,
        retry_delay=retry_delay,
        **prosody_kwargs,
    )
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            data = chunk.get("data")
            if isinstance(data, (bytes, bytearray)):
                chunks.append(bytes(data))
    audio = b"".join(chunks)
    if not audio:
        raise RuntimeError("Edge-TTS returned 0 audio bytes")
    return audio


def _synthesize_macos_say_fallback(text: str) -> bytes:
    """Offline fallback using macOS `say` when Edge-TTS WebSocket is transiently unavailable."""
    with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ["say", "-o", tmp_path, text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        with open(tmp_path, "rb") as fh:
            return fh.read()
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _convert_to_wav_16k_mono(audio_bytes: bytes, input_ext: str) -> bytes:
    """Convert MP3/AIFF bytes to 16kHz mono PCM16 WAV via ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=input_ext, delete=False) as src_tmp:
        src_tmp.write(audio_bytes)
        src_path = src_tmp.name
    dst_path = src_path + ".wav"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                src_path,
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                dst_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        with open(dst_path, "rb") as fh:
            return fh.read()
    finally:
        for p in (src_path, dst_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _format_exc_reason(exc: Exception, timeout_sec: float) -> str:
    return (
        f"timeout>{timeout_sec:.1f}s"
        if isinstance(exc, TimeoutError)
        else f"{type(exc).__name__}: {exc}"
    )


async def synthesize_audio(
    text: str,
    voice: str = DEFAULT_VOICE,
    emotion: str = "neutral",
    max_retries: int = 3,
) -> tuple[bytes, str, str, str, dict[str, str]]:
    resolved_emotion, prosody = resolve_emotion_prosody(emotion)
    prosody_kwargs = _filter_prosody_kwargs(
        rate=prosody.get("rate"),
        pitch=prosody.get("pitch"),
        volume=prosody.get("volume"),
    )
    t_start = time.perf_counter()
    logger.info(
        "Synthesizing Edge-TTS voice=%s emotion=%s params=%s max_retries=%d (inner_retries=%d)",
        voice,
        resolved_emotion,
        prosody_kwargs,
        max_retries,
        EDGE_TTS_INNER_MAX_RETRIES,
    )
    last_exc: Optional[Exception] = None
    attempts_run = 0
    for attempt in range(max_retries):
        elapsed = time.perf_counter() - t_start
        if attempt > 0 and elapsed >= EDGE_TTS_PROSODY_BUDGET_SEC:
            logger.warning(
                "Skipping remaining Edge-TTS prosody retries after %.2fs to reserve budget for plain default prosody",
                elapsed,
            )
            break
        attempts_run += 1
        attempt_t0 = time.perf_counter()
        try:
            audio = await asyncio.wait_for(
                _synthesize_edge_once(text, voice, **prosody_kwargs),
                timeout=EDGE_TTS_TIMEOUT_SEC,
            )
            attempt_ms = (time.perf_counter() - attempt_t0) * 1000.0
            logger.info(
                "Edge-TTS succeeded voice=%s emotion=%s attempt=%d/%d params=%s bytes=%d (%.0fms)",
                voice,
                resolved_emotion,
                attempt + 1,
                max_retries,
                prosody_kwargs,
                len(audio),
                attempt_ms,
            )
            return audio, "edge-tts", ".mp3", resolved_emotion, prosody_kwargs
        except Exception as exc:
            last_exc = exc
            attempt_ms = (time.perf_counter() - attempt_t0) * 1000.0
            reason = _format_exc_reason(exc, EDGE_TTS_TIMEOUT_SEC)
            logger.warning(
                "Edge-TTS attempt %d/%d failed voice=%s emotion=%s params=%s (%.0fms, %s)",
                attempt + 1,
                max_retries,
                voice,
                resolved_emotion,
                prosody_kwargs,
                attempt_ms,
                reason,
            )
            if attempt < max_retries - 1:
                await asyncio.sleep(0.2)

    if prosody_kwargs:
        elapsed = time.perf_counter() - t_start
        default_timeout = max(8.0, min(EDGE_TTS_TIMEOUT_SEC, EDGE_TTS_TOTAL_BUDGET_SEC - elapsed))
        logger.warning(
            "Retrying Edge-TTS with plain default prosody params={} voice=%s emotion=%s after %d failed prosody attempts (timeout=%.1fs)",
            voice,
            resolved_emotion,
            attempts_run,
            default_timeout,
        )
        default_t0 = time.perf_counter()
        try:
            audio = await asyncio.wait_for(
                _synthesize_edge_once(text, voice),
                timeout=default_timeout,
            )
            default_ms = (time.perf_counter() - default_t0) * 1000.0
            logger.info(
                "Edge-TTS succeeded with plain default prosody voice=%s emotion=%s params={} bytes=%d (%.0fms)",
                voice,
                resolved_emotion,
                len(audio),
                default_ms,
            )
            return audio, "edge-tts", ".mp3", resolved_emotion, {}
        except Exception as exc:
            last_exc = exc
            default_ms = (time.perf_counter() - default_t0) * 1000.0
            reason = _format_exc_reason(exc, default_timeout)
            logger.warning(
                "Edge-TTS plain default prosody failed voice=%s emotion=%s params={} (%.0fms, %s)",
                voice,
                resolved_emotion,
                default_ms,
                reason,
            )

    try:
        fallback_audio = await asyncio.to_thread(_synthesize_macos_say_fallback, text)
        if fallback_audio:
            fallback_reason = (
                _format_exc_reason(last_exc, EDGE_TTS_TIMEOUT_SEC)
                if last_exc is not None
                else "unknown"
            )
            logger.warning(
                "FALLBACK ACTIVE: Using robotic macOS `say` instead of Edge-TTS (voice=%s, emotion=%s, tried_params=%s, reason=%s)",
                voice,
                resolved_emotion,
                prosody_kwargs,
                fallback_reason,
            )
            return fallback_audio, "macos-say-fallback", ".aiff", resolved_emotion, prosody_kwargs
    except Exception as fb_exc:
        logger.error("macOS say fallback also failed: %s", fb_exc)

    assert last_exc is not None
    raise last_exc


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "engine": "edge-tts",
        "voice": DEFAULT_VOICE,
        "livetalking_url": (os.getenv("COLAB_LIVETALKING_URL") or "").strip().rstrip("/"),
    }


@app.post("/speak_vn")
async def speak_vn(payload: SpeakVnRequest) -> dict[str, Any]:
    voice = (payload.voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    t0 = time.perf_counter()
    try:
        raw_audio, engine_used, ext, resolved_emotion, prosody = await synthesize_audio(
            payload.text, voice=voice, emotion=payload.emotion
        )
        wav_bytes = await asyncio.to_thread(_convert_to_wav_16k_mono, raw_audio, ext)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Edge-TTS synthesis/conversion failed: {exc}",
        ) from exc

    livetalking_url = (
        (
            payload.livetalking_url
            if payload.livetalking_url is not None
            else (os.getenv("COLAB_LIVETALKING_URL") or "")
        )
        .strip()
        .rstrip("/")
    )
    livetalking_forwarded = False
    livetalking_status: Optional[int] = None
    livetalking_detail: Any = None

    if livetalking_url:
        async with httpx.AsyncClient(follow_redirects=True, timeout=20.0) as client:
            if payload.interrupt:
                try:
                    await client.post(
                        f"{livetalking_url}/interrupt_talk",
                        json={"sessionid": payload.sessionid},
                        timeout=5.0,
                    )
                except Exception as exc:
                    logger.debug("Best-effort /interrupt_talk skipped: %s", exc)

            try:
                resp = await client.post(
                    f"{livetalking_url}/humanaudio",
                    data={"sessionid": str(payload.sessionid)},
                    files={"file": ("speech.wav", wav_bytes, "audio/wav")},
                    timeout=20.0,
                )
                livetalking_status = resp.status_code
                livetalking_forwarded = 200 <= resp.status_code < 300
                try:
                    livetalking_detail = resp.json()
                except ValueError:
                    livetalking_detail = resp.text[:200]
                if not livetalking_forwarded:
                    logger.warning(
                        "LiveTalking /humanaudio (%s) returned HTTP %d: %s",
                        livetalking_url,
                        resp.status_code,
                        livetalking_detail,
                    )
            except Exception as exc:
                livetalking_detail = str(exc)
                logger.warning(
                    "Failed to forward audio to LiveTalking /humanaudio (%s): %s",
                    livetalking_url,
                    exc,
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": (not livetalking_url) or livetalking_forwarded,
        "engine": engine_used,
        "voice": voice,
        "emotion": resolved_emotion,
        "prosody": prosody,
        "sessionid": payload.sessionid,
        "interrupt": payload.interrupt,
        "text": payload.text,
        "audio_bytes": len(wav_bytes),
        "synthesis_ms": elapsed_ms,
        "livetalking_forwarded": livetalking_forwarded,
        "livetalking_status": livetalking_status,
        "livetalking_detail": livetalking_detail,
    }


@app.post("/tts")
async def tts_raw(payload: SpeakVnRequest) -> Response:
    voice = (payload.voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    try:
        raw_audio, _, ext, _, _ = await synthesize_audio(
            payload.text, voice=voice, emotion=payload.emotion
        )
        wav_bytes = await asyncio.to_thread(_convert_to_wav_16k_mono, raw_audio, ext)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Edge-TTS synthesis failed: {exc}",
        ) from exc
    return Response(content=wav_bytes, media_type="audio/wav")
