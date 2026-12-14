"""Avatar audio bridge & LiveTalking TTS client for MuseTalk 1.5 (Khâu 3).

Provides two integration modes between VieNeu-TTS (``:8001``) and
``lipku/LiveTalking`` (``:8010``):

- **Mode A — Zero-Patch Bridge** (:class:`AudioBridgeClient`):
  Calls ``POST /tts`` for 16 kHz PCM16 Mono WAV, optionally calls
  ``POST /interrupt_talk``, and pushes the WAV to ``POST /humanaudio`` without
  modifying upstream ``LiveTalking`` source code.
- **Mode B — Native ``BaseTTS`` Plugin** (:class:`VieneuStreamingTTS`):
  Streams raw 16 kHz PCM16 audio from ``POST /tts/stream``, slices it into
  exact 40 ms (640-sample / 1280-byte) float32 frames, and feeds
  ``parent.put_audio_frame(frame, datainfo)`` directly inside LiveTalking.
"""

from __future__ import annotations

import io
import os
import struct
import time
import wave
from contextlib import asynccontextmanager
from enum import Enum
from typing import Any, AsyncIterator, Iterable, Iterator, Optional

import httpx

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional pure-Python fallback
    np = None  # type: ignore[assignment]

MUSETALK_SAMPLE_RATE = 16000
MUSETALK_FPS = 25
SAMPLES_PER_FRAME = 640  # 40 ms @ 16 kHz
BYTES_PER_FRAME = 1280  # 640 samples * 2 bytes (PCM16 Mono)

DEFAULT_TTS_SERVER_URL = "http://127.0.0.1:8001"
DEFAULT_LIVETALKING_URL = "http://127.0.0.1:8010"
DEFAULT_VOICE_NAME = "user_clone"


class _FallbackState(Enum):
    RUNNING = 0
    PAUSE = 1


class _FallbackBaseTTS:
    """Minimal stand-in for ``LiveTalking/ttsreal.py:BaseTTS``.

    Allows :class:`VieneuStreamingTTS` to be imported and unit-tested cleanly on
    MacBook / CI environments without LiveTalking, PyTorch, or CUDA installed.
    """

    def __init__(self, opt: Any, parent: Any) -> None:
        self.opt = opt
        self.parent = parent
        self.fps: int = int(getattr(opt, "fps", MUSETALK_FPS))
        self.sample_rate: int = MUSETALK_SAMPLE_RATE
        self.chunk: int = self.sample_rate // self.fps
        self.input_stream = io.BytesIO()
        self.state: Any = _FallbackState.RUNNING


try:
    from ttsreal import BaseTTS as _LiveTalkingBaseTTS  # type: ignore[import-not-found]
    try:
        from ttsreal import State as _LiveTalkingState  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover
        _LiveTalkingState = _FallbackState  # type: ignore[misc, assignment]
    BaseTTS = _LiveTalkingBaseTTS
    _TTSState = _LiveTalkingState
except ImportError:
    BaseTTS = _FallbackBaseTTS  # type: ignore[misc, assignment]
    _TTSState = _FallbackState  # type: ignore[misc, assignment]


def validate_wav_16k_mono(wav_bytes: bytes) -> dict[str, Any]:
    """Validate that ``wav_bytes`` is a RIFF WAV 16000 Hz, 1-channel, 16-bit PCM file.

    Raises:
        ValueError: If ``wav_bytes`` is not a valid 16 kHz PCM16 Mono RIFF WAV.

    Returns:
        Metadata dictionary with ``sample_rate``, ``channels``, ``sample_width``,
        ``nframes``, and ``duration_sec``.
    """
    if not isinstance(wav_bytes, (bytes, bytearray)) or len(wav_bytes) < 44:
        raise ValueError("Invalid WAV: payload must be at least 44 bytes")

    if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Invalid WAV: missing RIFF/WAVE header")

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            comp_type = wf.getcomptype()
            nframes = wf.getnframes()
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"Invalid WAV container: {exc}") from exc

    if comp_type != "NONE":
        raise ValueError(f"Invalid WAV: expected uncompressed PCM, got {comp_type!r}")
    if channels != 1:
        raise ValueError(f"Invalid WAV: expected 1 channel (mono), got {channels}")
    if sample_width != 2:
        raise ValueError(
            f"Invalid WAV: expected 16-bit PCM (2 bytes/sample), got {sample_width * 8}-bit"
        )
    if sample_rate != MUSETALK_SAMPLE_RATE:
        raise ValueError(
            f"Invalid WAV: expected {MUSETALK_SAMPLE_RATE} Hz, got {sample_rate} Hz"
        )
    if nframes <= 0:
        raise ValueError("Invalid WAV: audio contains 0 frames")

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width": sample_width,
        "nframes": nframes,
        "duration_sec": nframes / float(sample_rate),
    }


def chunk_pcm16_to_frames(
    pcm_chunks: Iterable[bytes],
    samples_per_frame: int = SAMPLES_PER_FRAME,
    pad_last: bool = True,
) -> Iterator[bytes]:
    """Slice arbitrary incoming PCM16 byte chunks into exact fixed-size frames.

    Default frame size is ``640`` samples = ``1280`` bytes (40 ms @ 16 kHz Mono).
    When ``pad_last=True`` and trailing bytes remain after the stream ends, the
    final partial frame is zero-padded to ``samples_per_frame * 2`` bytes.
    """
    if samples_per_frame <= 0:
        raise ValueError(f"samples_per_frame must be positive, got {samples_per_frame}")

    bytes_per_frame = samples_per_frame * 2
    buffer = bytearray()

    for chunk in pcm_chunks:
        if not chunk:
            continue
        buffer.extend(chunk)
        while len(buffer) >= bytes_per_frame:
            yield bytes(buffer[:bytes_per_frame])
            del buffer[:bytes_per_frame]

    if buffer and pad_last:
        padding = bytes_per_frame - len(buffer)
        yield bytes(buffer) + (b"\x00" * padding)


def pcm16_frame_to_float32(frame_bytes: bytes) -> Any:
    """Convert little-endian PCM16 frame bytes to float32 values in ``[-1.0, 1.0]``.

    Returns a 1-D ``numpy.ndarray`` of dtype ``float32`` when ``numpy`` is
    installed, or a pure-Python ``list[float]`` fallback otherwise.
    """
    if len(frame_bytes) % 2 != 0:
        raise ValueError(
            f"PCM16 frame length must be even (2 bytes/sample), got {len(frame_bytes)} bytes"
        )

    if np is not None:
        return np.frombuffer(frame_bytes, dtype="<i2").astype(np.float32) / 32768.0

    sample_count = len(frame_bytes) // 2
    samples = struct.unpack(f"<{sample_count}h", frame_bytes)
    return [sample / 32768.0 for sample in samples]


def _safe_response_body(response: httpx.Response) -> Any:
    """Parse JSON body when available, falling back to plain text."""
    try:
        return response.json()
    except ValueError:
        return response.text


class AudioBridgeClient:
    """Mode A — Zero-Patch Bridge between VieNeu-TTS (:8001) and LiveTalking (:8010)."""

    def __init__(
        self,
        tts_server_url: Optional[str] = None,
        livetalking_url: Optional[str] = None,
        voice: Optional[str] = None,
        sample_rate: int = MUSETALK_SAMPLE_RATE,
        timeout: float = 30.0,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.tts_server_url = (
            tts_server_url or os.getenv("TTS_SERVER_URL") or DEFAULT_TTS_SERVER_URL
        ).rstrip("/")
        self.livetalking_url = (
            livetalking_url or os.getenv("LIVETALKING_URL") or DEFAULT_LIVETALKING_URL
        ).rstrip("/")
        self.voice = voice or os.getenv("VOICE_NAME") or DEFAULT_VOICE_NAME
        self.sample_rate = int(sample_rate)
        self.timeout = float(timeout)
        self._http_client = http_client
        self._managed_client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "AudioBridgeClient":
        if self._http_client is None and self._managed_client is None:
            self._managed_client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the internally managed ``httpx.AsyncClient`` if open."""
        if self._managed_client is not None:
            await self._managed_client.aclose()
            self._managed_client = None

    @asynccontextmanager
    async def _acquire_client(
        self, client: Optional[httpx.AsyncClient] = None
    ) -> AsyncIterator[httpx.AsyncClient]:
        if client is not None:
            yield client
            return
        if self._http_client is not None:
            yield self._http_client
            return
        if self._managed_client is not None:
            yield self._managed_client
            return
        async with httpx.AsyncClient(timeout=self.timeout) as ephemeral:
            yield ephemeral

    async def interrupt_talk(
        self,
        sessionid: int | str,
        *,
        _client: Optional[httpx.AsyncClient] = None,
    ) -> dict[str, Any]:
        """Interrupt active LiveTalking speech for ``sessionid``."""
        async with self._acquire_client(_client) as client:
            resp = await client.post(
                f"{self.livetalking_url}/interrupt_talk",
                json={"sessionid": sessionid},
            )
            resp.raise_for_status()
            return {
                "ok": True,
                "sessionid": sessionid,
                "status_code": resp.status_code,
                "response": _safe_response_body(resp),
            }

    async def send_wav_bytes(
        self,
        wav_bytes: bytes,
        sessionid: int | str,
        interrupt: bool = True,
        filename: str = "speech.wav",
        *,
        _client: Optional[httpx.AsyncClient] = None,
    ) -> dict[str, Any]:
        """Validate 16 kHz Mono WAV, optionally interrupt, and POST to ``/humanaudio``."""
        wav_info = validate_wav_16k_mono(wav_bytes)

        async with self._acquire_client(_client) as client:
            interrupt_status: Optional[int] = None
            if interrupt:
                interrupt_res = await self.interrupt_talk(
                    sessionid=sessionid, _client=client
                )
                interrupt_status = int(interrupt_res["status_code"])

            resp = await client.post(
                f"{self.livetalking_url}/humanaudio",
                files={"file": (filename, wav_bytes, "audio/wav")},
                data={"sessionid": str(sessionid)},
            )
            resp.raise_for_status()
            return {
                "ok": True,
                "sessionid": sessionid,
                "interrupt": interrupt,
                "interrupt_status": interrupt_status,
                "humanaudio_status": resp.status_code,
                "audio_bytes": len(wav_bytes),
                "wav_info": wav_info,
                "response": _safe_response_body(resp),
            }

    push_wav = send_wav_bytes

    async def synthesize_wav(
        self,
        text: str,
        voice: Optional[str] = None,
        normalize: bool = True,
        sample_rate: Optional[int] = None,
        *,
        _client: Optional[httpx.AsyncClient] = None,
    ) -> tuple[bytes, dict[str, str]]:
        """Call ``POST {tts_server_url}/tts`` and return ``(wav_bytes, headers)``."""
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")

        payload = {
            "text": text,
            "voice": voice or self.voice,
            "sample_rate": int(sample_rate or self.sample_rate),
            "normalize": bool(normalize),
        }

        async with self._acquire_client(_client) as client:
            resp = await client.post(
                f"{self.tts_server_url}/tts",
                json=payload,
            )
            resp.raise_for_status()
            return resp.content, dict(resp.headers)

    async def speak_text(
        self,
        text: str,
        sessionid: int | str,
        interrupt: bool = True,
        voice: Optional[str] = None,
        normalize: bool = True,
    ) -> dict[str, Any]:
        """Full Mode A flow: ``:8001/tts`` -> optional ``:8010/interrupt_talk`` -> ``:8010/humanaudio``."""
        t_start = time.perf_counter()
        target_voice = voice or self.voice

        async with self._acquire_client() as client:
            wav_bytes, tts_headers = await self.synthesize_wav(
                text=text,
                voice=target_voice,
                normalize=normalize,
                sample_rate=MUSETALK_SAMPLE_RATE,
                _client=client,
            )
            push_result = await self.send_wav_bytes(
                wav_bytes=wav_bytes,
                sessionid=sessionid,
                interrupt=interrupt,
                _client=client,
            )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "ok": True,
            "sessionid": sessionid,
            "text": text,
            "voice": target_voice,
            "interrupt": interrupt,
            "interrupt_status": push_result["interrupt_status"],
            "humanaudio_status": push_result["humanaudio_status"],
            "audio_bytes": push_result["audio_bytes"],
            "wav_info": push_result["wav_info"],
            "tts_headers": tts_headers,
            "total_ms": round(total_ms, 2),
        }


class VieneuStreamingTTS(BaseTTS):
    """Mode B — Native LiveTalking ``BaseTTS`` plugin streaming from ``/tts/stream``."""

    def __init__(
        self,
        opt: Any,
        parent: Any,
        tts_server_url: Optional[str] = None,
        voice: Optional[str] = None,
        timeout: float = 30.0,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        super().__init__(opt, parent)
        self.tts_server_url = (
            tts_server_url
            or getattr(opt, "tts_server_url", None)
            or os.getenv("TTS_SERVER_URL")
            or DEFAULT_TTS_SERVER_URL
        ).rstrip("/")
        self.voice = (
            voice
            or getattr(opt, "voice", None)
            or os.getenv("VOICE_NAME")
            or DEFAULT_VOICE_NAME
        )
        self.sample_rate = MUSETALK_SAMPLE_RATE
        self.fps = MUSETALK_FPS
        self.chunk = SAMPLES_PER_FRAME
        self.timeout = float(timeout)
        self._http_client = http_client

    def _is_interrupted(self) -> bool:
        """Return True if LiveTalking has paused or interrupted speech playback."""
        state = getattr(self, "state", None)
        pause_state = getattr(_TTSState, "PAUSE", None)
        if pause_state is not None and state == pause_state:
            return True
        if isinstance(state, str) and state.upper() == "PAUSE":
            return True
        if getattr(self, "interrupted", False):
            return True
        if getattr(self.parent, "interrupted", False):
            return True
        return False

    def txt_to_audio(self, msg: Any) -> int:
        """Stream PCM16 from ``/tts/stream`` and push 640-sample float32 frames.

        Args:
            msg: Either ``(text, datainfo)`` tuple (LiveTalking convention) or
                a plain ``str``.

        Returns:
            Number of 40 ms audio frames pushed to ``self.parent.put_audio_frame``.
        """
        if isinstance(msg, (tuple, list)):
            text = str(msg[0]) if len(msg) > 0 else ""
            datainfo: dict[str, Any] = (
                dict(msg[1]) if len(msg) > 1 and isinstance(msg[1], dict) else {}
            )
        else:
            text = str(msg)
            datainfo = {}

        if not text.strip():
            return 0

        payload = {
            "text": text,
            "voice": self.voice,
            "sample_rate": self.sample_rate,
            "normalize": True,
        }
        url = f"{self.tts_server_url}/tts/stream"
        frames_pushed = 0

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout)
        try:
            with client.stream("POST", url, json=payload) as response:
                response.raise_for_status()
                for frame_bytes in chunk_pcm16_to_frames(
                    response.iter_bytes(),
                    samples_per_frame=self.chunk,
                    pad_last=True,
                ):
                    if self._is_interrupted():
                        break
                    frame = pcm16_frame_to_float32(frame_bytes)
                    self.parent.put_audio_frame(frame, datainfo)
                    frames_pushed += 1
        finally:
            if owns_client:
                client.close()

        return frames_pushed
