"""Unit & API contract tests for `voice/tts_service.py` using mocked VieNeu-TTS."""

from __future__ import annotations

import io
import json
import math
import sys
import wave
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pytest
from fastapi.testclient import TestClient

from voice.tts_service import (
    _ensure_safe_hf_cache,
    _instantiate_vieneu,
    create_app,
    resample_48k_to_16k,
)


class MockVieneuEngine:
    """Lightweight deterministic mock of `vieneu.Vieneu` outputting 48kHz audio."""

    def __init__(self, native_sr: int = 48000) -> None:
        self.native_sr = native_sr
        self.registered_voices: list[tuple[str, str]] = []
        self.infer_calls: list[tuple[str, str]] = []
        self.stream_calls: list[tuple[str, str]] = []

    def add_voice(self, name: str, audio_path: str) -> None:
        self.registered_voices.append((name, audio_path))

    def _sine_wave(self, num_samples: int, freq_hz: float = 440.0) -> list[float]:
        return [
            0.25 * math.sin(2.0 * math.pi * freq_hz * i / self.native_sr)
            for i in range(num_samples)
        ]

    def infer(self, text: str, voice: str = "user_clone") -> list[float]:
        self.infer_calls.append((text, voice))
        # 0.5 seconds at 48kHz = 24,000 samples -> 8,000 samples at 16kHz
        return self._sine_wave(self.native_sr // 2)

    def infer_stream(
        self, text: str, voice: str = "user_clone"
    ) -> Iterator[list[float]]:
        self.stream_calls.append((text, voice))
        # 3 chunks of 0.1s each at 48kHz = 4,800 samples -> 1,600 samples at 16kHz
        for _ in range(3):
            yield self._sine_wave(self.native_sr // 10)


def _create_dummy_wav(path: Path, sample_rate: int = 48000, duration_sec: float = 0.2) -> None:
    n_samples = int(sample_rate * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_samples)


def test_resample_48k_to_16k_ratio_and_format() -> None:
    """48kHz -> 16kHz resampling must produce exact 1:3 sample count in PCM16."""
    audio_48k = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / 48000.0) for i in range(48000)]
    resampled = resample_48k_to_16k(audio_48k)
    assert len(resampled) == 16000
    assert max(abs(int(x)) for x in resampled) > 0
    assert max(int(x) for x in resampled) <= 32767
    assert min(int(x) for x in resampled) >= -32768


def test_health_endpoint_and_lifespan_registration(tmp_path: Path) -> None:
    """GET /health returns 200 OK with exact schema; lifespan registers voice & warms up."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        settings_override={
            "tts_mode": "v3turbo",
            "tts_device": "cpu",
            "tts_precision": "int8",
            "voice_ref_path": str(ref_wav),
            "voice_name": "user_clone",
            "native_sr": 48000,
        },
    )

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {
            "status": "ok",
            "engine": "vieneu",
            "mode": "v3turbo",
            "device": "cpu",
            "voice_loaded": "user_clone",
            "native_sr": 48000,
        }

    # add_voice called once, warmup infer called once
    assert mock_engine.registered_voices == [("user_clone", str(ref_wav))]
    assert len(mock_engine.infer_calls) == 1


def test_post_tts_returns_valid_16k_wav_and_headers(tmp_path: Path) -> None:
    """POST /tts returns 16kHz Mono 16-bit PCM WAV with X-TTFA-Ms, X-Gen-Ms, X-RTF."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        settings_override={"voice_ref_path": str(ref_wav)},
    )

    with TestClient(app) as client:
        resp = client.post(
            "/tts",
            json={
                "text": "Sản phẩm giá 280.000 VNĐ giảm 20% freeship!",
                "voice": "user_clone",
                "sample_rate": 16000,
                "normalize": True,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/wav")

        # Required latency headers
        for header in ("X-TTFA-Ms", "X-Gen-Ms", "X-RTF"):
            assert header in resp.headers
            assert float(resp.headers[header]) >= 0.0

        # Validate RIFF WAV header & PCM format
        with wave.open(io.BytesIO(resp.content), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getnframes() > 0


def test_post_tts_stream_returns_pcm16_stream(tmp_path: Path) -> None:
    """POST /tts/stream returns non-empty audio/pcm stream with even byte length."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        settings_override={"voice_ref_path": str(ref_wav)},
    )

    with TestClient(app) as client:
        resp = client.post(
            "/tts/stream",
            json={
                "text": (
                    "Xin chào mọi người đang xem livestream hôm nay. "
                    "Mình sẽ giới thiệu sản phẩm mới với mức giá cực kỳ ưu đãi cho tất cả các bạn nhé."
                ),
                "voice": "user_clone",
                "sample_rate": 16000,
                "normalize": True,
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/pcm")
        assert len(resp.content) > 0
        assert len(resp.content) % 2 == 0
        assert len(mock_engine.stream_calls) >= 1


def test_post_speak_vn_normalizes_and_calls_livetalking(tmp_path: Path) -> None:
    """POST /speak_vn normalizes text, calls /interrupt_talk then /humanaudio with 16k WAV."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    recorded_requests: list[dict[str, Any]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
                "content": request.content,
            }
        )
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        http_client=mock_http_client,
        settings_override={
            "voice_ref_path": str(ref_wav),
            "livetalking_url": "http://127.0.0.1:8010",
        },
    )

    with TestClient(app) as client:
        resp = client.post(
            "/speak_vn",
            json={
                "text": "Giá chỉ 280.000 VNĐ và freeship toàn quốc!",
                "sessionid": 42,
                "interrupt": True,
                "voice": "user_clone",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["sessionid"] == 42
        assert "VNĐ" not in body["normalized_text"]
        assert "freeship" not in body["normalized_text"].lower()

    assert len(recorded_requests) == 2

    # 1. /interrupt_talk
    req_int = recorded_requests[0]
    assert req_int["method"] == "POST"
    assert req_int["url"] == "http://127.0.0.1:8010/interrupt_talk"
    assert json.loads(req_int["content"].decode("utf-8")) == {"sessionid": 42}

    # 2. /humanaudio multipart WAV 16kHz + sessionid
    req_audio = recorded_requests[1]
    assert req_audio["method"] == "POST"
    assert req_audio["url"] == "http://127.0.0.1:8010/humanaudio"
    assert "multipart/form-data" in req_audio["headers"].get("content-type", "")
    assert b'name="sessionid"' in req_audio["content"]
    assert b"42" in req_audio["content"]
    assert b'name="file"' in req_audio["content"]
    assert b"RIFF" in req_audio["content"]
    assert b"WAVE" in req_audio["content"]


def test_post_speak_vn_without_interrupt(tmp_path: Path) -> None:
    """When interrupt=False, /speak_vn skips /interrupt_talk and only calls /humanaudio."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    urls_called: list[str] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        urls_called.append(str(request.url))
        return httpx.Response(200, json={"code": 0})

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        http_client=mock_http_client,
        settings_override={
            "voice_ref_path": str(ref_wav),
            "livetalking_url": "http://127.0.0.1:8010",
        },
    )

    with TestClient(app) as client:
        resp = client.post(
            "/speak_vn",
            json={
                "text": "Xin chào các bạn đang xem live!",
                "sessionid": "sess-99",
                "interrupt": False,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

    assert urls_called == ["http://127.0.0.1:8010/humanaudio"]


def test_emoji_only_input_returns_400_across_endpoints(tmp_path: Path) -> None:
    """Emoji-only text that becomes empty after normalization returns HTTP 400."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        settings_override={"voice_ref_path": str(ref_wav)},
    )

    with TestClient(app) as client:
        for endpoint, payload in (
            ("/tts", {"text": "🎉🔥✨", "normalize": True}),
            ("/tts/stream", {"text": "🎉🔥✨", "normalize": True}),
            ("/speak_vn", {"text": "🎉🔥✨", "sessionid": 1}),
        ):
            resp = client.post(endpoint, json=payload)
            assert resp.status_code == 400, f"Expected 400 on {endpoint}, got {resp.status_code}"
            assert "empty" in resp.json()["detail"].lower()


def test_post_speak_vn_livetalking_offline_returns_502(tmp_path: Path) -> None:
    """LiveTalking ConnectError or 5xx on /speak_vn returns clean HTTP 502 JSON."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(offline_handler))
    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        http_client=mock_http_client,
        settings_override={
            "voice_ref_path": str(ref_wav),
            "livetalking_url": "http://127.0.0.1:8010",
        },
    )

    with TestClient(app) as client:
        resp = client.post(
            "/speak_vn",
            json={"text": "Xin chào mọi người!", "sessionid": 7, "interrupt": True},
        )
        assert resp.status_code == 502
        assert "LiveTalking bridge error" in resp.json()["detail"]

    def server_error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable", request=request)

    mock_http_client_5xx = httpx.AsyncClient(
        transport=httpx.MockTransport(server_error_handler)
    )
    app_5xx = create_app(
        tts_engine=MockVieneuEngine(),
        http_client=mock_http_client_5xx,
        settings_override={
            "voice_ref_path": str(ref_wav),
            "livetalking_url": "http://127.0.0.1:8010",
        },
    )

    with TestClient(app_5xx) as client:
        resp = client.post(
            "/speak_vn",
            json={"text": "Xin chào mọi người!", "sessionid": 8, "interrupt": False},
        )
        assert resp.status_code == 502
        assert "LiveTalking bridge error" in resp.json()["detail"]


def test_voice_cli_runner_end_to_end_10_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end test of `voice/test_voice.py` against in-process mock TTS server."""
    from voice import test_voice

    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)
    out_dir = tmp_path / "voice_tests"

    mock_engine = MockVieneuEngine()
    app = create_app(
        tts_engine=mock_engine,
        settings_override={"voice_ref_path": str(ref_wav)},
    )

    with TestClient(app) as tc:

        class _ClientContextProxy:
            def __enter__(self) -> TestClient:
                return tc

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
                return False

        monkeypatch.setattr(
            test_voice.httpx,
            "Client",
            lambda **kwargs: _ClientContextProxy(),
        )

        # 1. Verify structured CaseResult objects from run_voice_tests()
        results = test_voice.run_voice_tests(
            base_url="http://testserver",
            voice="user_clone",
            output_dir=out_dir,
            rtf_threshold=0.6,
            ttfa_threshold_ms=800.0,
        )
        assert len(results) == 10
        for r in results:
            assert r.passed is True, f"Case {r.slug} failed: {r.error}"
            assert r.sample_rate == 16000
            assert r.channels == 1
            assert r.duration_sec > 0.0
            assert 0.0 <= r.ttfa_ms < 800.0
            assert 0.0 <= r.rtf < 0.6
            assert r.gen_ms >= 0.0

        # 2. Verify full CLI entrypoint main() + formatted table output
        out_dir_cli = tmp_path / "voice_tests_cli"
        exit_code = test_voice.main(
            [
                "--url",
                "http://testserver",
                "--voice",
                "user_clone",
                "--output-dir",
                str(out_dir_cli),
                "--device",
                "cpu",
            ]
        )
        assert exit_code == 0

        captured = capsys.readouterr()
        assert "10/10 PASS" in captured.out
        assert "TTFA_ms" in captured.out
        assert "RTF" in captured.out

        # 3. Verify all 10 generated WAV files are valid 16kHz Mono 16-bit PCM
        wav_files = sorted(out_dir_cli.glob("*.wav"))
        assert len(wav_files) == 10
        for wav_file in wav_files:
            with wave.open(str(wav_file), "rb") as wf:
                assert wf.getframerate() == 16000
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getnframes() > 0


def test_instantiate_vieneu_supports_v3turbo_and_legacy_signatures() -> None:
    """Confirm _instantiate_vieneu handles upstream V3TurboVieNeuTTS and legacy backbone_device."""
    captured_modern: dict[str, Any] = {}

    def modern_vieneu(mode: str = "standard", **kwargs: Any) -> dict[str, Any]:
        captured_modern["mode"] = mode
        captured_modern.update(kwargs)
        return captured_modern

    res_modern = _instantiate_vieneu(modern_vieneu, mode="v3turbo", device="cpu", precision="int8")
    assert res_modern == {
        "mode": "v3turbo",
        "device": "cpu",
        "backend": "onnx",
        "precision": "int8",
    }

    captured_legacy: dict[str, Any] = {}

    class LegacyVieneu:
        def __init__(self, mode: str, backbone_device: str, precision: str) -> None:
            captured_legacy["mode"] = mode
            captured_legacy["backbone_device"] = backbone_device
            captured_legacy["precision"] = precision

    _instantiate_vieneu(LegacyVieneu, mode="v3turbo", device="cpu", precision="int8")
    assert captured_legacy == {
        "mode": "v3turbo",
        "backbone_device": "cpu",
        "precision": "int8",
    }


def test_lifespan_add_voice_supports_ref_audio_signature(tmp_path: Path) -> None:
    """Confirm lifespan voice registration passes `ref_audio` for upstream vieneu engines."""
    ref_wav = tmp_path / "ref_clean.wav"
    _create_dummy_wav(ref_wav)

    class UpstreamVieneuEngine:
        def __init__(self) -> None:
            self.registered: list[tuple[str, str]] = []

        def add_voice(self, name: str, ref_audio: str) -> None:
            self.registered.append((name, ref_audio))

        def infer(self, text: str, voice: str = "user_clone") -> list[float]:
            return [0.0] * 4800

    engine = UpstreamVieneuEngine()
    app = create_app(
        tts_engine=engine,
        settings_override={
            "voice_ref_path": str(ref_wav),
            "voice_name": "user_clone",
        },
    )
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["voice_loaded"] == "user_clone"

    assert engine.registered == [("user_clone", str(ref_wav))]


def test_ensure_safe_hf_cache_redirects_drive_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """HF cache env vars pointing to /content/drive must redirect to /tmp/hf_cache."""
    monkeypatch.setenv("HF_HOME", "/content/drive/MyDrive/ai-livestream-cache/hf_cache")
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", "/content/drive/MyDrive/ai-livestream-cache/hf_cache")

    _ensure_safe_hf_cache()

    import os

    assert os.environ["HF_HOME"] == "/tmp/hf_cache"
    assert os.environ["HF_HUB_CACHE"] == "/tmp/hf_cache"
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == "/tmp/hf_cache"


