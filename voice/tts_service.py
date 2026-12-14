"""FastAPI TTS Service (:8001) powered by VieNeu-TTS (48kHz -> 16kHz PCM Mono).

Designed for single-worker deployment (`--workers 1`) on Google Colab Free T4
(CPU ONNX int8, 0 GB VRAM) or Vast.ai / local MacBook testing.

Endpoints:
    GET  /health      - Service & model status
    POST /tts         - Synthesize 16kHz Mono 16-bit PCM WAV with latency headers
    POST /tts/stream  - Stream 16kHz Mono 16-bit raw PCM chunks
    POST /speak_vn    - Normalize -> Synthesize 16kHz WAV -> Push to LiveTalking
"""

from __future__ import annotations

import array
import inspect
import io
import logging
import os
import struct
import time
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    from scipy.signal import resample_poly as _scipy_resample_poly
except ImportError:  # pragma: no cover
    _scipy_resample_poly = None

from voice.text_norm import normalize_vi_text, split_for_streaming

logger = logging.getLogger("voice.tts_service")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "app_config.yaml"


def load_app_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML config from `configs/app_config.yaml` with safe fallback."""
    if yaml is None or not config_path.is_file():
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
            return data if isinstance(data, dict) else {}
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to load config %s: %s", config_path, exc)
        return {}


def resolve_settings(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Merge environment variables over `configs/app_config.yaml` defaults."""
    cfg = config if config is not None else load_app_config()
    project_cfg = cfg.get("project", {}) if isinstance(cfg, dict) else {}
    ports_cfg = cfg.get("ports", {}) if isinstance(cfg, dict) else {}
    audio_cfg = cfg.get("audio", {}) if isinstance(cfg, dict) else {}

    livetalking_port = int(ports_cfg.get("livetalking", 8010))
    tts_port = int(ports_cfg.get("tts_service", 8001))
    default_voice_name = str(project_cfg.get("voice_name", "user_clone"))

    return {
        "tts_mode": os.getenv("TTS_MODE", "v3turbo"),
        "tts_device": os.getenv("TTS_DEVICE", "cpu"),
        "tts_precision": os.getenv("TTS_PRECISION", "int8"),
        "voice_ref_path": os.getenv("VOICE_REF_PATH", "data/voice_ref/ref_clean.wav"),
        "voice_name": os.getenv("VOICE_NAME", default_voice_name),
        "livetalking_url": os.getenv(
            "LIVETALKING_URL", f"http://127.0.0.1:{livetalking_port}"
        ).rstrip("/"),
        "tts_port": int(os.getenv("TTS_PORT", str(tts_port))),
        "native_sr": int(audio_cfg.get("ref_sample_rate", 48000)),
        "output_sr": int(audio_cfg.get("tts_output_rate", 16000)),
        "chunk_min_words": int(audio_cfg.get("chunk_min_words", 8)),
        "chunk_max_words": int(audio_cfg.get("chunk_max_words", 28)),
    }


def _to_float_samples(audio: Any) -> Any:
    """Convert raw audio output (ndarray, list, bytes) into float32 samples in [-1, 1]."""
    if isinstance(audio, tuple) and len(audio) >= 1:
        audio = audio[0]

    if isinstance(audio, (bytes, bytearray)):
        if len(audio) % 2 != 0:
            audio = audio[: len(audio) - 1]
        if np is not None:
            return np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        pcm = array.array("h")
        pcm.frombytes(audio)
        return [sample / 32768.0 for sample in pcm]

    if np is not None:
        arr = np.asarray(audio)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if np.issubdtype(arr.dtype, np.integer):
            return arr.astype(np.float32) / 32768.0
        return arr.astype(np.float32)

    samples = [float(x) for x in audio]
    if samples and max(abs(x) for x in samples) > 1.5:
        return [x / 32768.0 for x in samples]
    return samples


def _float_to_pcm16_array(samples: Any) -> Any:
    """Clip float samples to [-1.0, 1.0] and quantize to 16-bit signed PCM."""
    if np is not None:
        arr = np.asarray(samples, dtype=np.float32)
        arr = np.clip(arr, -1.0, 1.0)
        return np.round(arr * 32767.0).astype(np.int16)

    pcm = array.array("h")
    for val in samples:
        clipped = max(-1.0, min(1.0, float(val)))
        pcm.append(int(round(clipped * 32767.0)))
    return pcm


def resample_48k_to_16k(audio_48k: Any) -> Any:
    """Fast 3:1 resampling from 48kHz to 16kHz 16-bit PCM Mono.

    Prioritizes `scipy.signal.resample_poly(audio_48k, up=1, down=3)` as
    specified in `docs/PLAN.md`. Falls back to numpy or pure-Python 3-sample
    boxcar decimation when scipy is not installed in lightweight local envs.

    Returns:
        1D `numpy.ndarray` (`int16`) when numpy is available, else `array.array('h')`.
    """
    floats = _to_float_samples(audio_48k)

    if _scipy_resample_poly is not None and np is not None:
        if len(floats) == 0:
            return np.zeros(0, dtype=np.int16)
        resampled = _scipy_resample_poly(floats, up=1, down=3)
        return _float_to_pcm16_array(resampled)

    if np is not None:
        arr = np.asarray(floats, dtype=np.float32)
        usable = (len(arr) // 3) * 3
        if usable == 0:
            return np.zeros(0, dtype=np.int16)
        decimated = arr[:usable].reshape(-1, 3).mean(axis=1)
        return _float_to_pcm16_array(decimated)

    usable = (len(floats) // 3) * 3
    if usable == 0:
        return array.array("h")
    decimated_py = [
        (floats[i] + floats[i + 1] + floats[i + 2]) / 3.0
        for i in range(0, usable, 3)
    ]
    return _float_to_pcm16_array(decimated_py)


def resample_audio_to_pcm16(audio: Any, orig_sr: int, target_sr: int) -> bytes:
    """Resample audio from `orig_sr` to `target_sr` and return raw 16-bit PCM bytes."""
    if orig_sr == 48000 and target_sr == 16000:
        pcm_arr = resample_48k_to_16k(audio)
        return pcm16_to_bytes(pcm_arr)

    floats = _to_float_samples(audio)
    if orig_sr == target_sr or len(floats) == 0:
        return pcm16_to_bytes(_float_to_pcm16_array(floats))

    if _scipy_resample_poly is not None and np is not None:
        from math import gcd

        g = gcd(target_sr, orig_sr)
        resampled = _scipy_resample_poly(floats, up=target_sr // g, down=orig_sr // g)
        return pcm16_to_bytes(_float_to_pcm16_array(resampled))

    # Linear interpolation fallback for arbitrary rates without scipy
    ratio = target_sr / float(orig_sr)
    out_len = max(1, int(round(len(floats) * ratio)))
    if np is not None:
        arr = np.asarray(floats, dtype=np.float32)
        x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        resampled_np = np.interp(x_new, x_old, arr)
        return pcm16_to_bytes(_float_to_pcm16_array(resampled_np))

    out_py: list[float] = []
    n_in = len(floats)
    for i in range(out_len):
        src_pos = i / ratio
        idx = min(int(src_pos), n_in - 1)
        nxt = min(idx + 1, n_in - 1)
        frac = src_pos - idx
        out_py.append(floats[idx] * (1.0 - frac) + floats[nxt] * frac)
    return pcm16_to_bytes(_float_to_pcm16_array(out_py))


def pcm16_to_bytes(pcm_samples: Any) -> bytes:
    """Convert int16 array/ndarray to little-endian PCM16 bytes."""
    if isinstance(pcm_samples, (bytes, bytearray)):
        raw = bytes(pcm_samples)
        return raw[: len(raw) - (len(raw) % 2)]
    if np is not None and isinstance(pcm_samples, np.ndarray):
        return pcm_samples.astype("<i2", copy=False).tobytes()
    if isinstance(pcm_samples, array.array):
        return pcm_samples.tobytes()
    return struct.pack(f"<{len(pcm_samples)}h", *[int(x) for x in pcm_samples])


def encode_wav_pcm16(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16-bit Mono PCM bytes into a standard RIFF WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _ensure_safe_hf_cache(default_dir: str = "/tmp/hf_cache") -> None:
    """Redirect HF cache env vars away from Google Drive FUSE to avoid SafetensorError/INVALID_PROTOBUF."""
    drive_detected = False
    for var in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(var, "").strip()
        if val.startswith("/content/drive"):
            os.environ[var] = default_dir
            drive_detected = True
    if drive_detected:
        for var in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            val = os.environ.get(var, "").strip()
            if not val or val.startswith("/content/drive"):
                os.environ[var] = default_dir


def _instantiate_vieneu(
    vieneu_cls: Any,
    mode: str,
    device: str,
    precision: str,
) -> Any:
    """Instantiate VieNeu supporting both upstream V3TurboVieNeuTTS and legacy/mock signatures."""
    try:
        sig = inspect.signature(vieneu_cls)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    if "backbone_device" in params and "device" not in params and not has_var_kw:
        return vieneu_cls(mode=mode, backbone_device=device, precision=precision)

    modern_kwargs: dict[str, Any] = {
        "mode": mode,
        "device": device,
        "precision": precision,
    }
    if mode.lower() == "v3turbo" and device.lower() == "cpu":
        if "backend" in params or has_var_kw:
            modern_kwargs["backend"] = "onnx"

    try:
        return vieneu_cls(**modern_kwargs)
    except TypeError:
        if "backend" in modern_kwargs:
            try:
                return vieneu_cls(mode=mode, device=device, precision=precision)
            except TypeError:
                pass
        return vieneu_cls(mode=mode, backbone_device=device, precision=precision)


def _register_voice(engine: Any, voice_name: str, ref_path: Path) -> None:
    """Register reference voice supporting both `ref_audio` (upstream vieneu) and `audio_path` (mocks/legacy)."""
    add_voice = engine.add_voice
    ref_str = str(ref_path)
    try:
        sig = inspect.signature(add_voice)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    if "ref_audio" in params:
        add_voice(name=voice_name, ref_audio=ref_str)
        return
    if "audio_path" in params and not has_var_kw:
        add_voice(name=voice_name, audio_path=ref_str)
        return

    try:
        add_voice(name=voice_name, ref_audio=ref_str)
    except TypeError:
        add_voice(name=voice_name, audio_path=ref_str)


def create_default_vieneu_engine(mode: str, device: str, precision: str) -> Any:
    """Instantiate real VieNeu-TTS engine from the `vieneu` PyPI package."""
    _ensure_safe_hf_cache()
    from vieneu import Vieneu  # type: ignore[import-not-found]

    return _instantiate_vieneu(Vieneu, mode=mode, device=device, precision=precision)


def _infer_chunk(engine: Any, text: str, voice: str) -> Any:
    """Invoke synchronous synthesis on the TTS engine."""
    if hasattr(engine, "infer"):
        try:
            return engine.infer(text=text, voice=voice)
        except TypeError:
            return engine.infer(text)
    if hasattr(engine, "synthesize"):
        return engine.synthesize(text=text, voice=voice)
    raise RuntimeError("TTS engine does not expose infer() or synthesize()")


def _infer_stream_chunks(engine: Any, text: str, voice: str) -> Iterator[Any]:
    """Yield audio chunks from `engine.infer_stream()` with fallback to `infer()`."""
    if hasattr(engine, "infer_stream"):
        try:
            stream = engine.infer_stream(text=text, voice=voice)
        except TypeError:
            stream = engine.infer_stream(text)
        for chunk in stream:
            if chunk is not None:
                yield chunk
        return

    yield _infer_chunk(engine, text=text, voice=voice)


def _resolve_ref_path(voice_ref_path: str) -> Path:
    path = Path(voice_ref_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


async def _push_to_livetalking(
    wav_bytes: bytes,
    sessionid: int | str,
    interrupt: bool,
    livetalking_url: str,
    http_client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    """Push 16kHz WAV to LiveTalking via AudioBridgeClient (if available) or httpx."""
    try:
        from avatar.custom_tts_client import AudioBridgeClient  # type: ignore[import-not-found]
    except ImportError:
        AudioBridgeClient = None

    if AudioBridgeClient is not None and http_client is None:
        bridge = AudioBridgeClient(livetalking_url=livetalking_url)
        if hasattr(bridge, "send_wav_bytes"):
            result = await bridge.send_wav_bytes(
                wav_bytes=wav_bytes,
                sessionid=sessionid,
                interrupt=interrupt,
            )
            return {"bridge": "AudioBridgeClient", "result": result}
        if hasattr(bridge, "push_wav"):
            result = await bridge.push_wav(
                wav_bytes=wav_bytes,
                sessionid=sessionid,
                interrupt=interrupt,
            )
            return {"bridge": "AudioBridgeClient", "result": result}

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=30.0)
    try:
        interrupt_status: Optional[int] = None
        if interrupt:
            resp_int = await client.post(
                f"{livetalking_url}/interrupt_talk",
                json={"sessionid": sessionid},
            )
            resp_int.raise_for_status()
            interrupt_status = resp_int.status_code

        resp_audio = await client.post(
            f"{livetalking_url}/humanaudio",
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            data={"sessionid": str(sessionid)},
        )
        resp_audio.raise_for_status()
        return {
            "bridge": "httpx",
            "interrupt_status": interrupt_status,
            "humanaudio_status": resp_audio.status_code,
        }
    finally:
        if owns_client:
            await client.aclose()


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input Vietnamese text")
    voice: str = Field(default="user_clone", description="Registered voice name")
    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    normalize: bool = Field(default=True, description="Apply normalize_vi_text")


class SpeakVNRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Input Vietnamese text")
    sessionid: int | str = Field(default=0, description="LiveTalking WebRTC session ID")
    interrupt: bool = Field(default=True, description="Interrupt ongoing avatar speech")
    voice: str = Field(default="user_clone", description="Registered voice name")


def create_app(
    tts_engine: Any = None,
    engine_factory: Optional[Callable[[str, str, str], Any]] = None,
    http_client: Optional[httpx.AsyncClient] = None,
    settings_override: Optional[dict[str, Any]] = None,
) -> FastAPI:
    """Build the FastAPI TTS application with optional dependency injection."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        _ensure_safe_hf_cache()
        settings = resolve_settings()
        if settings_override:
            settings.update(settings_override)

        application.state.settings = settings
        application.state.http_client = http_client

        engine = getattr(application.state, "tts_engine", None) or tts_engine
        if engine is None:
            factory = engine_factory or create_default_vieneu_engine
            engine = factory(
                settings["tts_mode"],
                settings["tts_device"],
                settings["tts_precision"],
            )
        application.state.tts_engine = engine

        voice_name = settings["voice_name"]
        ref_path = _resolve_ref_path(settings["voice_ref_path"])
        voice_loaded: Optional[str] = getattr(application.state, "voice_loaded", None)

        if ref_path.is_file() and hasattr(engine, "add_voice"):
            _register_voice(engine, voice_name=voice_name, ref_path=ref_path)
            voice_loaded = voice_name
            logger.info("Registered voice '%s' from %s", voice_name, ref_path)
        else:
            if voice_loaded is None:
                voice_loaded = getattr(engine, "voice_loaded", voice_name)
            logger.warning(
                "Voice reference file not found at %s; skipping add_voice()", ref_path
            )

        application.state.voice_loaded = voice_loaded

        # Run 1 short warmup utterance to prime ONNX/runtime graph
        try:
            _infer_chunk(engine, text="Xin chào.", voice=voice_name)
            logger.info("TTS engine warmup completed.")
        except Exception as exc:  # pragma: no cover
            logger.warning("TTS warmup failed (continuing): %s", exc)

        yield

    application = FastAPI(
        title="AI Livestream MVP — VieNeu-TTS Service",
        version="0.1.0",
        lifespan=lifespan,
    )

    if tts_engine is not None:
        application.state.tts_engine = tts_engine
    if http_client is not None:
        application.state.http_client = http_client

    def _get_engine(request: Request) -> Any:
        engine = getattr(request.app.state, "tts_engine", None)
        if engine is None:
            raise HTTPException(status_code=503, detail="TTS engine is not initialized")
        return engine

    def _get_settings(request: Request) -> dict[str, Any]:
        settings = getattr(request.app.state, "settings", None)
        if settings is None:
            settings = resolve_settings()
            request.app.state.settings = settings
        return settings

    def _synthesize_wav(
        engine: Any,
        settings: dict[str, Any],
        text: str,
        voice: str,
        sample_rate: int,
        normalize: bool,
    ) -> tuple[bytes, str, float, float, float]:
        t_start = time.perf_counter()
        processed_text = normalize_vi_text(text) if normalize else text.strip()
        if not processed_text:
            raise HTTPException(
                status_code=400, detail="Text is empty after normalization"
            )

        chunks = split_for_streaming(
            processed_text,
            min_words=settings["chunk_min_words"],
            max_words=settings["chunk_max_words"],
        )
        if not chunks:
            chunks = [processed_text]

        native_sr = int(settings["native_sr"])
        pcm_parts: list[bytes] = []
        ttfa_ms: Optional[float] = None

        for chunk_text in chunks:
            raw_audio = _infer_chunk(engine, text=chunk_text, voice=voice)
            pcm_chunk = resample_audio_to_pcm16(raw_audio, native_sr, sample_rate)
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0
            if pcm_chunk:
                pcm_parts.append(pcm_chunk)

        pcm_all = b"".join(pcm_parts)
        wav_bytes = encode_wav_pcm16(pcm_all, sample_rate=sample_rate)

        gen_ms = (time.perf_counter() - t_start) * 1000.0
        if ttfa_ms is None:
            ttfa_ms = gen_ms

        duration_sec = len(pcm_all) / float(2 * sample_rate) if sample_rate > 0 else 0.0
        rtf = (gen_ms / 1000.0) / duration_sec if duration_sec > 0 else 0.0
        return wav_bytes, processed_text, ttfa_ms, gen_ms, rtf

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        settings = _get_settings(request)
        return {
            "status": "ok",
            "engine": "vieneu",
            "mode": settings["tts_mode"],
            "device": settings["tts_device"],
            "voice_loaded": getattr(
                request.app.state, "voice_loaded", settings["voice_name"]
            ),
            "native_sr": int(settings["native_sr"]),
        }

    @application.post("/tts")
    async def tts_endpoint(payload: TTSRequest, request: Request) -> Response:
        engine = _get_engine(request)
        settings = _get_settings(request)
        wav_bytes, _, ttfa_ms, gen_ms, rtf = _synthesize_wav(
            engine=engine,
            settings=settings,
            text=payload.text,
            voice=payload.voice,
            sample_rate=payload.sample_rate,
            normalize=payload.normalize,
        )
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-TTFA-Ms": f"{ttfa_ms:.2f}",
                "X-Gen-Ms": f"{gen_ms:.2f}",
                "X-RTF": f"{rtf:.4f}",
            },
        )

    @application.post("/tts/stream")
    async def tts_stream_endpoint(
        payload: TTSRequest, request: Request
    ) -> StreamingResponse:
        engine = _get_engine(request)
        settings = _get_settings(request)

        processed_text = (
            normalize_vi_text(payload.text) if payload.normalize else payload.text.strip()
        )
        if not processed_text:
            raise HTTPException(
                status_code=400, detail="Text is empty after normalization"
            )

        text_chunks = split_for_streaming(
            processed_text,
            min_words=settings["chunk_min_words"],
            max_words=settings["chunk_max_words"],
        )
        if not text_chunks:
            text_chunks = [processed_text]

        native_sr = int(settings["native_sr"])
        target_sr = payload.sample_rate

        def _pcm_generator() -> Iterable[bytes]:
            for sentence_chunk in text_chunks:
                for raw_chunk in _infer_stream_chunks(
                    engine, text=sentence_chunk, voice=payload.voice
                ):
                    pcm_bytes = resample_audio_to_pcm16(raw_chunk, native_sr, target_sr)
                    if pcm_bytes:
                        yield pcm_bytes

        return StreamingResponse(
            _pcm_generator(),
            media_type="audio/pcm",
            headers={
                "X-Sample-Rate": str(target_sr),
                "X-Channels": "1",
                "X-Sample-Width": "2",
            },
        )

    @application.post("/speak_vn")
    async def speak_vn_endpoint(
        payload: SpeakVNRequest, request: Request
    ) -> dict[str, Any]:
        engine = _get_engine(request)
        settings = _get_settings(request)
        target_sr = int(settings["output_sr"])

        wav_bytes, normalized_text, ttfa_ms, gen_ms, rtf = _synthesize_wav(
            engine=engine,
            settings=settings,
            text=payload.text,
            voice=payload.voice,
            sample_rate=target_sr,
            normalize=True,
        )

        try:
            bridge_info = await _push_to_livetalking(
                wav_bytes=wav_bytes,
                sessionid=payload.sessionid,
                interrupt=payload.interrupt,
                livetalking_url=settings["livetalking_url"],
                http_client=getattr(request.app.state, "http_client", None),
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"LiveTalking bridge error: {exc}",
            ) from exc

        return {
            "ok": True,
            "sessionid": payload.sessionid,
            "normalized_text": normalized_text,
            "interrupt": payload.interrupt,
            "ttfa_ms": round(ttfa_ms, 2),
            "gen_ms": round(gen_ms, 2),
            "rtf": round(rtf, 4),
            "audio_bytes": len(wav_bytes),
            "bridge": bridge_info,
        }

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = resolve_settings()
    uvicorn.run(
        "voice.tts_service:app",
        host="0.0.0.0",
        port=_settings["tts_port"],
        workers=1,
    )
