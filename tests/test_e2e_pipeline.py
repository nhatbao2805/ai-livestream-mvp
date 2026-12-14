"""Phase 5 End-to-End Pipeline Tests for AI Livestream MVP.

Implements the 4 canonical tests specified in `docs/PLAN.md` Section 5.1:
  1. test_env_and_config
  2. test_colab_tunnels_reachable
  3. test_gemini_livestream_reply
  4. test_tts_and_bridge_contract

Supports dual execution mode:
  - Default (local MacBook CI): deterministic FastAPI TestClient + mocked
    upstream httpx transports and stubbed Gemini / VieNeu engines.
  - Live mode (`E2E_LIVE=1`): probes real Colab tunnels (`COLAB_TTS_URL`,
    `COLAB_LIVETALKING_URL`) and real Gemini API (`GEMINI_API_KEY`) when set.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import yaml
from dotenv import dotenv_values
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orchestrator.llm_responder import (
    GeminiResponder,
    RuntimeConfig,
    _is_valid_api_key,
    create_app as create_orchestrator_app,
)
from voice.tts_service import create_app as create_tts_app

ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
ENV_PATH = PROJECT_ROOT / ".env"
APP_CONFIG_PATH = PROJECT_ROOT / "configs" / "app_config.yaml"

_VIETNAMESE_DIACRITICS_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
    flags=re.IGNORECASE,
)


def _is_live_mode() -> bool:
    return os.getenv("E2E_LIVE", "").strip().lower() in {"1", "true", "yes"}


def _is_real_tunnel_url(url: str) -> bool:
    cleaned = (url or "").strip().rstrip("/")
    return bool(
        cleaned
        and cleaned.startswith(("http://", "https://"))
        and "xxxx-" not in cleaned
    )


def _assert_valid_wav_16k_mono_pcm16(wav_bytes: bytes) -> None:
    """Validate RIFF/WAVE header and 16kHz Mono 16-bit PCM format."""
    assert len(wav_bytes) > 44, "WAV payload is too short to contain audio frames"
    assert wav_bytes[:4] == b"RIFF", f"Expected RIFF header, got {wav_bytes[:4]!r}"
    assert wav_bytes[8:12] == b"WAVE", f"Expected WAVE header, got {wav_bytes[8:12]!r}"

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == 16000, f"Expected 16000 Hz, got {wf.getframerate()}"
        assert wf.getnchannels() == 1, f"Expected 1 channel (Mono), got {wf.getnchannels()}"
        assert wf.getsampwidth() == 2, f"Expected 16-bit PCM (2 bytes), got {wf.getsampwidth()}"
        assert wf.getnframes() > 0, "WAV file contains zero audio frames"


class _StubVieneuEngine:
    """Deterministic 48kHz audio generator mimicking VieNeu-TTS for CI."""

    voice_loaded = "user_clone"

    def __init__(self, native_sr: int = 48000, duration_sec: float = 0.5) -> None:
        self.native_sr = native_sr
        self.duration_sec = duration_sec
        self.registered_voices: dict[str, str] = {}
        self.calls: list[tuple[str, str]] = []

    def add_voice(self, name: str, ref_audio: str | None = None, audio_path: str | None = None) -> None:
        self.registered_voices[name] = ref_audio or audio_path or ""
        self.voice_loaded = name

    def infer(self, text: str, voice: str = "user_clone") -> list[float]:
        self.calls.append((text, voice))
        num_samples = int(self.native_sr * self.duration_sec)
        freq = 440.0
        return [
            0.25 * math.sin(2.0 * math.pi * freq * i / self.native_sr)
            for i in range(num_samples)
        ]


class _StubGeminiClient:
    """Stubbed google-genai client returning a realistic Vietnamese reply with markdown."""

    def __init__(self, raw_reply: str) -> None:
        self.requests: list[dict[str, Any]] = []
        self._raw_reply = raw_reply
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.requests.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self._raw_reply)


# ---------------------------------------------------------------------------
# Test 1: Environment & Central YAML Configuration
# ---------------------------------------------------------------------------


def test_env_and_config() -> None:
    """Validate `.env.example` (and `.env` if present) and `configs/app_config.yaml`."""
    assert ENV_EXAMPLE_PATH.is_file(), f"Missing {ENV_EXAMPLE_PATH}"
    assert APP_CONFIG_PATH.is_file(), f"Missing {APP_CONFIG_PATH}"

    env_example = dotenv_values(ENV_EXAMPLE_PATH)
    assert "GEMINI_API_KEY" in env_example
    assert env_example.get("GEMINI_MODEL") == "gemini-2.5-flash"
    assert env_example.get("AVATAR_ID") == "host_vn_01"
    assert env_example.get("VOICE_NAME") == "user_clone"
    assert env_example.get("LOCAL_PORT") == "8080"
    assert ":8001" in (env_example.get("TTS_SERVER_URL") or "")
    assert ":8010" in (env_example.get("LIVETALKING_URL") or "")
    assert env_example.get("COLAB_TTS_URL")
    assert env_example.get("COLAB_LIVETALKING_URL")

    if ENV_PATH.is_file():
        env_actual = dotenv_values(ENV_PATH)
        assert isinstance(env_actual, dict)
        assert env_actual.get("AVATAR_ID", "host_vn_01") == "host_vn_01"
        assert env_actual.get("VOICE_NAME", "user_clone") == "user_clone"
        assert env_actual.get("LOCAL_PORT", "8080") == "8080"
        assert env_actual.get("GEMINI_MODEL", "gemini-2.5-flash") == "gemini-2.5-flash"

    with APP_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    assert isinstance(cfg, dict)
    assert cfg["project"]["avatar_id"] == "host_vn_01"
    assert cfg["project"]["voice_name"] == "user_clone"

    assert cfg["ports"]["tts_service"] == 8001
    assert cfg["ports"]["livetalking"] == 8010
    assert cfg["ports"]["web_control"] == 8080

    assert cfg["audio"]["tts_output_rate"] == 16000
    assert cfg["audio"]["ref_sample_rate"] == 48000
    assert cfg["audio"]["channels"] == 1

    assert cfg["video"]["fps"] == 25
    assert cfg["llm"]["model"] == "gemini-2.5-flash"

    ice_servers = cfg.get("webrtc", {}).get("ice_servers", [])
    assert isinstance(ice_servers, list) and len(ice_servers) >= 1
    assert any(
        isinstance(entry, dict) and entry.get("urls") for entry in ice_servers
    ), "At least one WebRTC ICE server entry with urls must be configured"


# ---------------------------------------------------------------------------
# Test 2: Colab Tunnel Reachability via Orchestrator GET /api/status
# ---------------------------------------------------------------------------


def test_colab_tunnels_reachable() -> None:
    """Verify `GET /api/status` returns 200 OK in < 2000ms with valid status payloads."""
    live_tts_url = (os.getenv("COLAB_TTS_URL") or "").strip().rstrip("/")
    live_lt_url = (os.getenv("COLAB_LIVETALKING_URL") or "").strip().rstrip("/")

    if _is_live_mode() and _is_real_tunnel_url(live_tts_url) and _is_real_tunnel_url(live_lt_url):
        runtime = RuntimeConfig.from_sources()
        runtime.colab_tts_url = live_tts_url
        runtime.colab_livetalking_url = live_lt_url
        app = create_orchestrator_app(runtime_config=runtime)
    else:
        mock_tts_url = "https://mock-tts.trycloudflare.com"
        mock_lt_url = "https://mock-livetalking.trycloudflare.com"

        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url == httpx.URL(f"{mock_tts_url}/health"):
                return httpx.Response(
                    200,
                    json={
                        "status": "ok",
                        "engine": "vieneu",
                        "mode": "v3turbo",
                        "device": "cpu",
                        "voice_loaded": "user_clone",
                        "native_sr": 48000,
                    },
                )
            if request.url == httpx.URL(f"{mock_lt_url}/"):
                return httpx.Response(200, text="LiveTalking Ready")
            return httpx.Response(404, json={"detail": f"Unexpected URL {request.url}"})

        runtime = RuntimeConfig.from_sources()
        runtime.colab_tts_url = mock_tts_url
        runtime.colab_livetalking_url = mock_lt_url
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        app = create_orchestrator_app(runtime_config=runtime, http_client=http_client)

    with TestClient(app) as client:
        t0 = time.perf_counter()
        resp = client.get("/api/status")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert resp.status_code == 200
    assert elapsed_ms < 2000.0, f"/api/status took {elapsed_ms:.1f}ms (>= 2000ms)"

    payload = resp.json()
    assert "tts" in payload and "livetalking" in payload
    assert payload["tts"]["online"] is True
    assert isinstance(payload["tts"]["rtt_ms"], (int, float))
    assert payload["tts"]["rtt_ms"] < 2000.0

    assert payload["livetalking"]["online"] is True
    assert isinstance(payload["livetalking"]["rtt_ms"], (int, float))
    assert payload["livetalking"]["rtt_ms"] < 2000.0
    assert payload["livetalking"]["status_code"] is not None


# ---------------------------------------------------------------------------
# Test 3: Gemini Vietnamese Livestream Reply Contract
# ---------------------------------------------------------------------------


def test_gemini_livestream_reply() -> None:
    """Verify Vietnamese comment reply has diacritics, zero markdown */#, < 60 words, < 3000ms."""
    sample_comment = "Shop ơi áo này bao nhiêu tiền vậy?"
    live_api_key = (os.getenv("GEMINI_API_KEY") or "").strip()

    if _is_live_mode() and _is_valid_api_key(live_api_key):
        runtime = RuntimeConfig.from_sources()
        responder = GeminiResponder(
            api_key=live_api_key,
            model=runtime.gemini_model,
            system_prompt=runtime.llm_system_prompt,
            temperature=runtime.llm_temperature,
            max_output_tokens=runtime.llm_max_output_tokens,
            max_retries=runtime.llm_max_retries,
        )
        t0 = time.perf_counter()
        reply_text = asyncio.run(responder.generate_reply("Minh Anh", sample_comment))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    else:
        mock_tts_url = "https://mock-tts.trycloudflare.com"
        forwarded_speak_payloads: list[dict[str, Any]] = []

        def _tts_handler(request: httpx.Request) -> httpx.Response:
            if request.url == httpx.URL(f"{mock_tts_url}/speak_vn"):
                forwarded_speak_payloads.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(
                    200,
                    json={"ok": True, "sessionid": 101, "audio_bytes": 16044},
                )
            return httpx.Response(404)

        stub_gemini = _StubGeminiClient(
            "**Chào Minh Anh nhé!** #livestream Mẫu áo này hiện có giá 280 nghìn đồng "
            "và đang miễn phí vận chuyển toàn quốc. Bạn thích màu nào để mình lên mẫu luôn nha! 🔥"
        )
        runtime = RuntimeConfig.from_sources()
        runtime.colab_tts_url = mock_tts_url
        responder = GeminiResponder(
            api_key="stub-key",
            model=runtime.gemini_model,
            system_prompt=runtime.llm_system_prompt,
            client=stub_gemini,
        )
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(_tts_handler))
        app = create_orchestrator_app(
            runtime_config=runtime,
            llm_client=responder,
            http_client=http_client,
        )

        with TestClient(app) as client:
            t0 = time.perf_counter()
            resp = client.post(
                "/api/comment",
                json={
                    "sessionid": 101,
                    "viewer_name": "Minh Anh",
                    "comment": sample_comment,
                    "interrupt": True,
                },
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["llm_ms"] < 3000.0
        reply_text = body["reply_text"]
        assert len(forwarded_speak_payloads) == 1
        assert forwarded_speak_payloads[0]["text"] == reply_text

    assert reply_text, "Reply text must not be empty"
    assert _VIETNAMESE_DIACRITICS_RE.search(reply_text), (
        f"Expected Vietnamese diacritics in reply: {reply_text!r}"
    )
    assert "*" not in reply_text, f"Markdown '*' leaked into reply: {reply_text!r}"
    assert "#" not in reply_text, f"Markdown '#' leaked into reply: {reply_text!r}"
    word_count = len(reply_text.split())
    assert word_count < 60, f"Reply too long ({word_count} words >= 60): {reply_text!r}"
    assert elapsed_ms < 3000.0, f"Gemini reply took {elapsed_ms:.1f}ms (>= 3000ms)"


# ---------------------------------------------------------------------------
# Test 4: TTS 16kHz WAV Output & `/speak_vn` Bridge Contract
# ---------------------------------------------------------------------------


def test_tts_and_bridge_contract() -> None:
    """Verify `POST /tts` returns valid 16kHz Mono 16-bit WAV and `POST /speak_vn` bridge works."""
    live_tts_url = (os.getenv("COLAB_TTS_URL") or "").strip().rstrip("/")

    if _is_live_mode() and _is_real_tunnel_url(live_tts_url):
        with httpx.Client(timeout=30.0) as client:
            tts_resp = client.post(
                f"{live_tts_url}/tts",
                json={
                    "text": "Xin chào mọi người, áo này giá 280.000 VNĐ ạ.",
                    "voice": "user_clone",
                    "sample_rate": 16000,
                    "normalize": True,
                },
            )
        assert tts_resp.status_code == 200
        assert tts_resp.headers.get("content-type", "").startswith("audio/wav")
        _assert_valid_wav_16k_mono_pcm16(tts_resp.content)
        return

    livetalking_calls: list[tuple[str, bytes, dict[str, str]]] = []
    livetalking_base = "http://127.0.0.1:8010"

    def _lt_handler(request: httpx.Request) -> httpx.Response:
        livetalking_calls.append(
            (request.url.path, request.content, dict(request.headers))
        )
        if request.url.path == "/interrupt_talk":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["sessionid"] == 42
            return httpx.Response(200, json={"code": 0})
        if request.url.path == "/humanaudio":
            return httpx.Response(200, json={"code": 0, "msg": "ok"})
        return httpx.Response(404)

    stub_engine = _StubVieneuEngine(native_sr=48000, duration_sec=0.5)
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_lt_handler))
    tts_app = create_tts_app(
        tts_engine=stub_engine,
        http_client=mock_http,
        settings_override={
            "livetalking_url": livetalking_base,
            "voice_name": "user_clone",
            "native_sr": 48000,
            "output_sr": 16000,
        },
    )

    with TestClient(tts_app) as client:
        # 1. Verify POST /tts WAV contract (48kHz -> 16kHz Mono 16-bit PCM)
        tts_resp = client.post(
            "/tts",
            json={
                "text": "Xin chào mọi người, áo này giá 280.000 VNĐ ạ.",
                "voice": "user_clone",
                "sample_rate": 16000,
                "normalize": True,
            },
        )
        assert tts_resp.status_code == 200
        assert tts_resp.headers["content-type"].startswith("audio/wav")
        assert "x-ttfa-ms" in tts_resp.headers
        assert "x-gen-ms" in tts_resp.headers
        assert "x-rtf" in tts_resp.headers
        _assert_valid_wav_16k_mono_pcm16(tts_resp.content)

        # 2. Verify POST /speak_vn bridge contract (interrupt -> multipart /humanaudio)
        speak_resp = client.post(
            "/speak_vn",
            json={
                "text": "Áo này giá 150k, freeship toàn quốc!",
                "sessionid": 42,
                "interrupt": True,
                "voice": "user_clone",
            },
        )
        assert speak_resp.status_code == 200
        speak_data = speak_resp.json()
        assert speak_data["ok"] is True
        assert speak_data["sessionid"] == 42
        assert speak_data["interrupt"] is True
        assert speak_data["audio_bytes"] > 44
        assert "miễn phí vận chuyển" in speak_data["normalized_text"].lower()
        assert speak_data["bridge"]["interrupt_status"] == 200
        assert speak_data["bridge"]["humanaudio_status"] == 200

    assert [path for path, _, _ in livetalking_calls] == [
        "/interrupt_talk",
        "/humanaudio",
    ]
    humanaudio_body = livetalking_calls[1][1]
    assert b'name="sessionid"' in humanaudio_body
    assert b"42" in humanaudio_body
    assert b"RIFF" in humanaudio_body and b"WAVE" in humanaudio_body
