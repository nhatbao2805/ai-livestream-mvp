"""Phase 3 (Khâu 3) unit, contract & integration tests for AI Livestream MVP.

Covers:
1. `avatar/custom_tts_client.py` Mode A (`AudioBridgeClient`) + live hook
   integration with `voice/tts_service.py` `POST /speak_vn`.
2. `avatar/custom_tts_client.py` Mode B (`VieneuStreamingTTS`,
   `chunk_pcm16_to_frames`, `pcm16_frame_to_float32`).
3. `scripts/preprocess_video.py` CLI parsing, FFmpeg/ffprobe validation,
   real FFmpeg synthetic E2E test, and `--run_genavatar` + `--skip_if_exists`.
4. `notebooks/colab_livestream_demo.ipynb` JSON schema, 8-cell structure,
   Python AST validation (ignoring `!`/`%` magics), and required markers.
5. `avatar/requirements-avatar.txt` and `data/avatar_ref/README.md` checks.
"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pytest
from fastapi.testclient import TestClient

from avatar import (
    BYTES_PER_FRAME,
    MUSETALK_FPS,
    MUSETALK_SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    AudioBridgeClient,
    VieneuStreamingTTS,
    chunk_pcm16_to_frames,
    pcm16_frame_to_float32,
    validate_wav_16k_mono,
)
from avatar import custom_tts_client
from scripts import preprocess_video
from voice.tts_service import create_app


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_wav_bytes(
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
    n_frames: int = 1600,
) -> bytes:
    """Create a valid in-memory RIFF WAV byte payload."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        if sample_width == 2:
            samples = [
                int(8000 * math.sin(2.0 * math.pi * 440.0 * i / max(sample_rate, 1)))
                for i in range(n_frames * channels)
            ]
            wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        else:
            wf.writeframes(b"\x80" * (n_frames * channels * sample_width))
    return buf.getvalue()


def _make_pcm16_bytes(num_samples: int, freq_hz: float = 440.0) -> bytes:
    samples = [
        int(16000 * math.sin(2.0 * math.pi * freq_hz * i / 16000.0))
        for i in range(num_samples)
    ]
    return struct.pack(f"<{num_samples}h", *samples)


class _MockVieneuEngine:
    """Deterministic 48kHz mock TTS engine for live /speak_vn bridge test."""

    def __init__(self, native_sr: int = 48000) -> None:
        self.native_sr = native_sr

    def add_voice(self, name: str, audio_path: str) -> None:
        pass

    def infer(self, text: str, voice: str = "user_clone") -> list[float]:
        # 0.25s at 48kHz -> 4,000 samples at 16kHz
        return [
            0.2 * math.sin(2.0 * math.pi * 440.0 * i / self.native_sr)
            for i in range(self.native_sr // 4)
        ]


# ---------------------------------------------------------------------------
# 1. Mode A — AudioBridgeClient & validate_wav_16k_mono
# ---------------------------------------------------------------------------


def test_avatar_package_constants() -> None:
    assert MUSETALK_SAMPLE_RATE == 16000
    assert MUSETALK_FPS == 25
    assert SAMPLES_PER_FRAME == 640
    assert BYTES_PER_FRAME == 1280


def test_validate_wav_16k_mono_valid_and_invalid() -> None:
    valid_wav = _make_wav_bytes(sample_rate=16000, channels=1, sample_width=2, n_frames=1600)
    info = validate_wav_16k_mono(valid_wav)
    assert info["sample_rate"] == 16000
    assert info["channels"] == 1
    assert info["sample_width"] == 2
    assert info["nframes"] == 1600
    assert math.isclose(info["duration_sec"], 0.1, rel_tol=1e-6)

    # Too short / non-RIFF
    with pytest.raises(ValueError, match="44 bytes"):
        validate_wav_16k_mono(b"short")
    with pytest.raises(ValueError, match="RIFF/WAVE"):
        validate_wav_16k_mono(b"NOPE" + b"\x00" * 60)

    # Wrong sample rate (48kHz)
    wav_48k = _make_wav_bytes(sample_rate=48000, channels=1, sample_width=2, n_frames=480)
    with pytest.raises(ValueError, match="16000 Hz"):
        validate_wav_16k_mono(wav_48k)

    # Wrong channels (stereo)
    wav_stereo = _make_wav_bytes(sample_rate=16000, channels=2, sample_width=2, n_frames=800)
    with pytest.raises(ValueError, match="mono"):
        validate_wav_16k_mono(wav_stereo)

    # Wrong bit depth (8-bit)
    wav_8bit = _make_wav_bytes(sample_rate=16000, channels=1, sample_width=1, n_frames=800)
    with pytest.raises(ValueError, match="16-bit"):
        validate_wav_16k_mono(wav_8bit)

    # Zero frames
    wav_empty = _make_wav_bytes(sample_rate=16000, channels=1, sample_width=2, n_frames=0)
    with pytest.raises(ValueError, match="0 frames"):
        validate_wav_16k_mono(wav_empty)


def test_audio_bridge_send_wav_bytes_interrupt_true_and_false() -> None:
    wav_bytes = _make_wav_bytes()
    recorded: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
                "content": request.content,
            }
        )
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            bridge = AudioBridgeClient(
                livetalking_url="http://127.0.0.1:8010",
                http_client=client,
            )

            # interrupt=True -> /interrupt_talk then /humanaudio
            res_int = await bridge.send_wav_bytes(
                wav_bytes=wav_bytes, sessionid=12, interrupt=True
            )
            assert res_int["ok"] is True
            assert res_int["interrupt"] is True
            assert res_int["interrupt_status"] == 200
            assert res_int["humanaudio_status"] == 200
            assert res_int["audio_bytes"] == len(wav_bytes)

            # interrupt=False -> only /humanaudio (also via push_wav alias)
            recorded.clear()
            res_no_int = await bridge.push_wav(
                wav_bytes=wav_bytes, sessionid="sess-7", interrupt=False
            )
            assert res_no_int["ok"] is True
            assert res_no_int["interrupt"] is False
            assert res_no_int["interrupt_status"] is None
            assert res_no_int["humanaudio_status"] == 200

    asyncio.run(_run())

    # After clearing before interrupt=False call, only 1 request was made
    assert len(recorded) == 1
    assert recorded[0]["url"] == "http://127.0.0.1:8010/humanaudio"
    assert b'name="sessionid"' in recorded[0]["content"]
    assert b"sess-7" in recorded[0]["content"]
    assert b'name="file"' in recorded[0]["content"]
    assert b"RIFF" in recorded[0]["content"]


def test_audio_bridge_speak_text_full_flow() -> None:
    wav_bytes = _make_wav_bytes()
    calls: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url), request.content))
        if request.url.path == "/tts":
            return httpx.Response(
                200,
                content=wav_bytes,
                headers={
                    "content-type": "audio/wav",
                    "X-TTFA-Ms": "120.50",
                    "X-Gen-Ms": "210.00",
                    "X-RTF": "0.2100",
                },
            )
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    async def _run() -> dict[str, Any]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            bridge = AudioBridgeClient(
                tts_server_url="http://127.0.0.1:8001",
                livetalking_url="http://127.0.0.1:8010",
                voice="user_clone",
                http_client=client,
            )
            return await bridge.speak_text(
                text="Xin chào mọi người đang xem livestream!",
                sessionid=99,
                interrupt=True,
            )

    result = asyncio.run(_run())
    assert result["ok"] is True
    assert result["sessionid"] == 99
    assert result["voice"] == "user_clone"
    assert result["interrupt_status"] == 200
    assert result["humanaudio_status"] == 200
    assert result["audio_bytes"] == len(wav_bytes)
    assert result["total_ms"] >= 0.0

    assert [url for _, url, _ in calls] == [
        "http://127.0.0.1:8001/tts",
        "http://127.0.0.1:8010/interrupt_talk",
        "http://127.0.0.1:8010/humanaudio",
    ]
    tts_body = json.loads(calls[0][2].decode("utf-8"))
    assert tts_body["sample_rate"] == 16000
    assert tts_body["voice"] == "user_clone"
    assert tts_body["normalize"] is True
    assert json.loads(calls[1][2].decode("utf-8")) == {"sessionid": 99}


def test_audio_bridge_rejects_invalid_wav_and_propagates_http_errors() -> None:
    http_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_called
        http_called = True
        return httpx.Response(503, text="Service Unavailable", request=request)

    async def _run_invalid_wav() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            bridge = AudioBridgeClient(http_client=client)
            with pytest.raises(ValueError, match="Invalid WAV"):
                await bridge.send_wav_bytes(b"not-a-wav", sessionid=1, interrupt=True)

    asyncio.run(_run_invalid_wav())
    assert http_called is False

    # HTTP 503 error propagation
    valid_wav = _make_wav_bytes()

    async def _run_http_503() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            bridge = AudioBridgeClient(http_client=client)
            with pytest.raises(httpx.HTTPStatusError):
                await bridge.send_wav_bytes(valid_wav, sessionid=1, interrupt=True)

    asyncio.run(_run_http_503())
    assert http_called is True

    # Offline ConnectError propagation
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    async def _run_offline() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(offline_handler)) as client:
            bridge = AudioBridgeClient(http_client=client)
            with pytest.raises(httpx.ConnectError):
                await bridge.send_wav_bytes(valid_wav, sessionid=1, interrupt=False)

    asyncio.run(_run_offline())


def test_tts_service_speak_vn_live_hook_uses_audio_bridge_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm `voice/tts_service.py` POST /speak_vn imports and uses `AudioBridgeClient`."""
    ref_wav = tmp_path / "ref_clean.wav"
    ref_wav.write_bytes(_make_wav_bytes(sample_rate=48000, n_frames=4800))

    recorded_urls: list[str] = []

    def lt_handler(request: httpx.Request) -> httpx.Response:
        recorded_urls.append(str(request.url))
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    real_async_client = httpx.AsyncClient

    def _patched_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(lt_handler)
        return real_async_client(*args, **kwargs)

    # Patch httpx.AsyncClient inside avatar.custom_tts_client so AudioBridgeClient
    # uses MockTransport when voice/tts_service.py instantiates it with http_client=None.
    monkeypatch.setattr(custom_tts_client.httpx, "AsyncClient", _patched_async_client)

    app = create_app(
        tts_engine=_MockVieneuEngine(),
        http_client=None,
        settings_override={
            "voice_ref_path": str(ref_wav),
            "livetalking_url": "http://127.0.0.1:8010",
        },
    )

    with TestClient(app) as client:
        resp = client.post(
            "/speak_vn",
            json={
                "text": "Bốn phương mười hướng, mua bún bò buổi sáng bốn mươi nghìn đồng!",
                "sessionid": 55,
                "interrupt": True,
                "voice": "user_clone",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["bridge"]["bridge"] == "AudioBridgeClient"
        assert body["bridge"]["result"]["ok"] is True
        assert body["bridge"]["result"]["interrupt_status"] == 200
        assert body["bridge"]["result"]["humanaudio_status"] == 200
        assert body["bridge"]["result"]["wav_info"]["sample_rate"] == 16000

    assert recorded_urls == [
        "http://127.0.0.1:8010/interrupt_talk",
        "http://127.0.0.1:8010/humanaudio",
    ]


# ---------------------------------------------------------------------------
# 2. Mode B — VieneuStreamingTTS, chunk_pcm16_to_frames, pcm16_frame_to_float32
# ---------------------------------------------------------------------------


def test_chunk_pcm16_to_frames_irregular_chunks_and_zero_padding() -> None:
    # Total = 100 + 500 + 2000 + 300 = 2900 bytes = 2 * 1280 + 340 tail bytes
    raw = _make_pcm16_bytes(1450)  # 2900 bytes
    assert len(raw) == 2900
    irregular = [raw[0:100], b"", raw[100:600], raw[600:2600], raw[2600:2900]]

    frames = list(chunk_pcm16_to_frames(irregular, samples_per_frame=640, pad_last=True))
    assert len(frames) == 3
    assert all(len(f) == 1280 for f in frames)
    assert frames[0] == raw[0:1280]
    assert frames[1] == raw[1280:2560]
    assert frames[2][:340] == raw[2560:2900]
    assert frames[2][340:] == b"\x00" * (1280 - 340)

    # pad_last=False drops trailing partial frame
    frames_no_pad = list(
        chunk_pcm16_to_frames(irregular, samples_per_frame=640, pad_last=False)
    )
    assert len(frames_no_pad) == 2
    assert frames_no_pad == frames[:2]

    with pytest.raises(ValueError):
        list(chunk_pcm16_to_frames([b"\x00\x00"], samples_per_frame=0))


def test_pcm16_frame_to_float32_bounds_and_accuracy() -> None:
    # Edge values: -32768, -16384, 0, 16384, 32767
    edge_pcm = struct.pack("<5h", -32768, -16384, 0, 16384, 32767)
    floats = pcm16_frame_to_float32(edge_pcm)
    assert len(floats) == 5
    assert math.isclose(float(floats[0]), -1.0, abs_tol=1e-6)
    assert math.isclose(float(floats[1]), -0.5, abs_tol=1e-6)
    assert math.isclose(float(floats[2]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(floats[3]), 0.5, abs_tol=1e-6)
    assert 0.9999 < float(floats[4]) <= 1.0
    assert all(-1.0 <= float(v) <= 1.0 for v in floats)

    # Odd byte length rejected
    with pytest.raises(ValueError, match="even"):
        pcm16_frame_to_float32(b"\x00\x01\x02")


def test_vieneu_streaming_tts_pushes_exact_640_sample_frames_and_supports_interrupt() -> None:
    # 1500 samples = 3000 bytes -> 2 full 1280-byte frames + 1 padded 1280-byte frame = 3 frames
    stream_pcm = _make_pcm16_bytes(1500)

    def stream_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/tts/stream"
        body = json.loads(request.content.decode("utf-8"))
        assert body["sample_rate"] == 16000
        assert body["voice"] == "user_clone"

        class _IrregularByteStream(httpx.SyncByteStream):
            def __iter__(self):
                yield stream_pcm[:333]
                yield stream_pcm[333:1700]
                yield stream_pcm[1700:]

        return httpx.Response(
            200,
            headers={"content-type": "audio/pcm"},
            stream=_IrregularByteStream(),
        )

    class _FakeParent:
        def __init__(self, interrupt_after: int | None = None) -> None:
            self.frames: list[tuple[Any, dict[str, Any]]] = []
            self.interrupted = False
            self._interrupt_after = interrupt_after

        def put_audio_frame(self, frame: Any, datainfo: dict[str, Any]) -> None:
            self.frames.append((frame, datainfo))
            if self._interrupt_after is not None and len(self.frames) >= self._interrupt_after:
                self.interrupted = True

    opt = types.SimpleNamespace(fps=25, tts_server_url="http://127.0.0.1:8001", voice="user_clone")

    with httpx.Client(transport=httpx.MockTransport(stream_handler)) as sync_client:
        parent = _FakeParent()
        tts = VieneuStreamingTTS(opt=opt, parent=parent, http_client=sync_client)
        pushed = tts.txt_to_audio(("Xin chào livestream!", {"sessionid": 7}))
        assert pushed == 3
        assert len(parent.frames) == 3
        for frame, info in parent.frames:
            assert len(frame) == SAMPLES_PER_FRAME == 640
            assert all(-1.0 <= float(x) <= 1.0 for x in frame)
            assert info == {"sessionid": 7}

        # Empty text pushes 0 frames
        assert tts.txt_to_audio(("   ", {})) == 0

        # Interrupt stops streaming after 1 frame
        parent_int = _FakeParent(interrupt_after=1)
        tts_int = VieneuStreamingTTS(opt=opt, parent=parent_int, http_client=sync_client)
        pushed_int = tts_int.txt_to_audio("Câu bị ngắt giữa chừng!")
        assert pushed_int == 1
        assert len(parent_int.frames) == 1


# ---------------------------------------------------------------------------
# 3. scripts/preprocess_video.py — CLI, validation, FFmpeg & genavatar
# ---------------------------------------------------------------------------


def test_preprocess_video_cli_parse_args() -> None:
    args = preprocess_video.parse_args(["--input", "data/avatar_ref/raw_host.mp4"])
    assert args.input == "data/avatar_ref/raw_host.mp4"
    assert args.output == "data/avatar_ref/processed_host_25fps.mp4"
    assert args.avatar_id == "host_vn_01"
    assert args.fps == 25
    assert args.max_height == 720
    assert args.max_sec == 60.0
    assert args.bbox_shift == 0
    assert args.livetalking_dir == "/content/LiveTalking"
    assert args.run_genavatar is False
    assert args.skip_if_exists is False

    custom = preprocess_video.parse_args(
        [
            "--input",
            "in.mp4",
            "--output",
            "out.mp4",
            "--avatar_id",
            "host_02",
            "--fps",
            "25",
            "--max_height",
            "540",
            "--max_sec",
            "45",
            "--bbox_shift",
            "5",
            "--livetalking_dir",
            "/tmp/lt",
            "--run_genavatar",
            "--skip_if_exists",
        ]
    )
    assert custom.avatar_id == "host_02"
    assert custom.max_height == 540
    assert custom.max_sec == 45.0
    assert custom.bbox_shift == 5
    assert custom.run_genavatar is True
    assert custom.skip_if_exists is True


def test_validate_processed_video_pass_warning_and_fail_cases() -> None:
    good_meta = {
        "r_frame_rate": "25/1",
        "fps": 25.0,
        "width": 1280,
        "height": 720,
        "has_audio": False,
        "duration_sec": 35.0,
    }
    assert preprocess_video.validate_processed_video(good_meta) == []

    # Duration > max_sec -> warning only (does not raise)
    long_meta = dict(good_meta, duration_sec=75.0)
    warnings = preprocess_video.validate_processed_video(long_meta, max_sec=60.0)
    assert len(warnings) == 1
    assert "exceeds recommended max_sec" in warnings[0]

    # Wrong FPS -> raises
    with pytest.raises(preprocess_video.VideoPreprocessError, match="25 FPS"):
        preprocess_video.validate_processed_video(
            dict(good_meta, r_frame_rate="30/1", fps=30.0)
        )

    # Height > 720 -> raises
    with pytest.raises(preprocess_video.VideoPreprocessError, match="height"):
        preprocess_video.validate_processed_video(dict(good_meta, height=1080))

    # Has audio stream -> raises
    with pytest.raises(preprocess_video.VideoPreprocessError, match="audio"):
        preprocess_video.validate_processed_video(dict(good_meta, has_audio=True))

    # Non-positive duration -> raises
    with pytest.raises(preprocess_video.VideoPreprocessError, match="duration"):
        preprocess_video.validate_processed_video(dict(good_meta, duration_sec=0.0))


def test_run_ffmpeg_normalize_command_and_fps_mode_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_cmds: list[list[str]] = []

    def fake_run_subprocess(cmd: list[str], step_name: str, *, cwd: Path | None = None):
        captured_cmds.append(cmd)
        if "-vsync" in cmd:
            raise preprocess_video.VideoPreprocessError(
                "FFmpeg video normalization failed (exit 1): Unrecognized option 'vsync'."
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(preprocess_video.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(preprocess_video, "_run_subprocess", fake_run_subprocess)

    in_file = tmp_path / "raw.mp4"
    out_file = tmp_path / "processed.mp4"
    preprocess_video.run_ffmpeg_normalize(in_file, out_file, fps=25, max_height=720)

    assert len(captured_cmds) == 2
    assert "-vsync" in captured_cmds[0]
    assert "-fps_mode" in captured_cmds[1]
    for cmd in captured_cmds:
        assert "-an" in cmd
        assert "libx264" in cmd
        assert "yuv420p" in cmd
        assert "fps=25,scale=-2:'min(720,ih)':flags=lanczos" in cmd


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed on host",
)
def test_preprocess_video_real_ffmpeg_and_mocked_genavatar_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Real FFmpeg E2E: 30fps 1080p video with audio -> 25/1 FPS, <=720p, 0 audio + genavatar + skip."""
    raw_video = tmp_path / "raw_host.mp4"
    processed_video = tmp_path / "processed_host_25fps.mp4"

    # Generate synthetic 1.0s 1920x1080 @ 30fps video WITH a 440Hz audio stream
    gen_cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=1.0:size=1920x1080:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1.0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(raw_video),
    ]
    subprocess.run(gen_cmd, check=True)
    assert raw_video.is_file()

    # Create mock LiveTalking repo with genavatar_musetalk.py
    lt_dir = tmp_path / "LiveTalking"
    lt_dir.mkdir(parents=True)
    mock_genavatar = lt_dir / "genavatar_musetalk.py"
    mock_genavatar.write_text(
        """
import argparse
import pickle
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--video_path", required=True)
parser.add_argument("--avatar_id", required=True)
parser.add_argument("--bbox_shift", type=int, default=0)
args = parser.parse_args()

avatar_dir = Path("data") / "avatars" / args.avatar_id
full_imgs = avatar_dir / "full_imgs"
full_imgs.mkdir(parents=True, exist_ok=True)
(full_imgs / "00000000.png").write_bytes(b"PNG_FRAME_0")
(full_imgs / "00000001.png").write_bytes(b"PNG_FRAME_1")
with (avatar_dir / "coords.pkl").open("wb") as fh:
    pickle.dump([(0, 0, 100, 100)], fh)
with (avatar_dir / "mask_coords_list.pkl").open("wb") as fh:
    pickle.dump([(0, 0, 100, 100)], fh)
""",
        encoding="utf-8",
    )

    # First run: normalize + ffprobe + genavatar
    exit_code = preprocess_video.main(
        [
            "--input",
            str(raw_video),
            "--output",
            str(processed_video),
            "--avatar_id",
            "host_vn_01",
            "--max_height",
            "720",
            "--bbox_shift",
            "0",
            "--livetalking_dir",
            str(lt_dir),
            "--run_genavatar",
            "--skip_if_exists",
        ]
    )
    assert exit_code == 0
    report_1 = json.loads(capsys.readouterr().out)
    assert report_1["status"] == "OK"
    assert report_1["cached"] is False
    assert report_1["video"]["r_frame_rate"] == "25/1"
    assert report_1["video"]["fps"] == 25.0
    assert report_1["video"]["height"] <= 720
    assert report_1["video"]["has_audio"] is False
    assert report_1["video"]["duration_sec"] > 0.0
    assert report_1["genavatar"]["has_coords_pkl"] is True
    assert report_1["genavatar"]["has_mask_coords_list_pkl"] is True
    assert report_1["genavatar"]["full_imgs_count"] == 2

    avatar_dir = lt_dir / "data" / "avatars" / "host_vn_01"
    assert (avatar_dir / "coords.pkl").is_file()
    assert (avatar_dir / "full_imgs" / "00000000.png").is_file()

    # Second run with --skip_if_exists: short-circuits even if raw_video is deleted
    raw_video.unlink()
    exit_code_2 = preprocess_video.main(
        [
            "--input",
            str(raw_video),
            "--output",
            str(processed_video),
            "--avatar_id",
            "host_vn_01",
            "--livetalking_dir",
            str(lt_dir),
            "--run_genavatar",
            "--skip_if_exists",
        ]
    )
    assert exit_code_2 == 0
    report_2 = json.loads(capsys.readouterr().out)
    assert report_2["status"] == "OK"
    assert report_2["cached"] is True
    assert report_2["has_coords_pkl"] is True
    assert report_2["full_imgs_count"] == 2


def test_find_genavatar_script_discovers_avatars_musetalk_and_sets_pythonpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm find_genavatar_script() discovers avatars/musetalk/genavatar.py and run_genavatar sets PYTHONPATH."""
    lt_dir = tmp_path / "LiveTalking"
    script_path = lt_dir / "avatars" / "musetalk" / "genavatar.py"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    # Also place an unrelated wav2lip genavatar.py to ensure it is not chosen over musetalk
    wav2lip_script = lt_dir / "avatars" / "wav2lip" / "genavatar.py"
    wav2lip_script.parent.mkdir(parents=True, exist_ok=True)
    wav2lip_script.write_text("# wav2lip\n", encoding="utf-8")

    # Top-level module inside LiveTalking to verify PYTHONPATH includes livetalking_dir
    (lt_dir / "lt_root_marker.py").write_text("MARKER = 'ok'\n", encoding="utf-8")
    script_path.write_text(
        """
import argparse
import os
import pickle
from pathlib import Path
import lt_root_marker

assert lt_root_marker.MARKER == "ok"

parser = argparse.ArgumentParser()
parser.add_argument("--video_path", required=True)
parser.add_argument("--avatar_id", required=True)
parser.add_argument("--bbox_shift", type=int, default=0)
args = parser.parse_args()

avatar_dir = Path("data") / "avatars" / args.avatar_id
full_imgs = avatar_dir / "full_imgs"
full_imgs.mkdir(parents=True, exist_ok=True)
(full_imgs / "00000000.png").write_bytes(b"PNG")
with (avatar_dir / "coords.pkl").open("wb") as fh:
    pickle.dump([(0, 0, 10, 10)], fh)
(avatar_dir / "pythonpath.txt").write_text(os.environ.get("PYTHONPATH", ""), encoding="utf-8")
""",
        encoding="utf-8",
    )

    found = preprocess_video.find_genavatar_script(lt_dir)
    assert found == script_path

    # Run genavatar with pre-existing PYTHONPATH and verify both entries are preserved
    fake_video = tmp_path / "processed.mp4"
    fake_video.write_bytes(b"FAKE_MP4")
    monkeypatch.setenv("PYTHONPATH", "/existing/custom/path")

    info = preprocess_video.run_genavatar(
        fake_video,
        avatar_id="host_vn_01",
        livetalking_dir=lt_dir,
        bbox_shift=0,
    )
    assert info["script_path"] == str(script_path)
    assert info["has_coords_pkl"] is True
    assert info["full_imgs_count"] == 1

    recorded_pp = (lt_dir / "data" / "avatars" / "host_vn_01" / "pythonpath.txt").read_text(
        encoding="utf-8"
    )
    assert str(lt_dir) in recorded_pp
    assert "/existing/custom/path" in recorded_pp

    # Recursive fallback: genavatar.py under a directory whose name contains "musetalk" (case-insensitive)
    lt_recursive = tmp_path / "LiveTalkingRecursive"
    other_gen = lt_recursive / "avatars" / "ultralight" / "genavatar.py"
    other_gen.parent.mkdir(parents=True, exist_ok=True)
    other_gen.write_text("# other\n", encoding="utf-8")

    nested_musetalk = lt_recursive / "custom" / "MuseTalk_v15" / "genavatar.py"
    nested_musetalk.parent.mkdir(parents=True, exist_ok=True)
    nested_musetalk.write_text("# musetalk\n", encoding="utf-8")

    assert preprocess_video.find_genavatar_script(lt_recursive) == nested_musetalk


def test_run_genavatar_auto_detects_modern_and_legacy_flag_styles(
    tmp_path: Path,
) -> None:
    """Confirm run_genavatar() supports both modern `--file` and legacy `--video_path` CLI flags."""
    fake_video = tmp_path / "processed.mp4"
    fake_video.write_bytes(b"FAKE_MP4")

    # 1. Modern LiveTalking/avatars/musetalk/genavatar.py (--file, --avatar_id, --save_path, --version, --bbox_shift)
    lt_modern = tmp_path / "LiveTalkingModern"
    modern_script = lt_modern / "avatars" / "musetalk" / "genavatar.py"
    modern_script.parent.mkdir(parents=True, exist_ok=True)
    modern_script.write_text(
        """
import argparse
import json
import pickle
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--file", required=True)
parser.add_argument("--avatar_id", required=True)
parser.add_argument("--save_path", required=True)
parser.add_argument("--version", default="v15")
parser.add_argument("--bbox_shift", type=int, default=0)
args = parser.parse_args()

avatar_dir = Path(args.save_path) / args.avatar_id
full_imgs = avatar_dir / "full_imgs"
full_imgs.mkdir(parents=True, exist_ok=True)
(full_imgs / "00000000.png").write_bytes(b"PNG_MODERN")
with (avatar_dir / "coords.pkl").open("wb") as fh:
    pickle.dump([(0, 0, 10, 10)], fh)
(avatar_dir / "args.json").write_text(
    json.dumps(vars(args)), encoding="utf-8"
)
""",
        encoding="utf-8",
    )

    modern_info = preprocess_video.run_genavatar(
        fake_video,
        avatar_id="host_modern",
        livetalking_dir=lt_modern,
        bbox_shift=3,
    )
    assert modern_info["script_path"] == str(modern_script)
    assert modern_info["has_coords_pkl"] is True
    assert modern_info["full_imgs_count"] == 1

    modern_args = json.loads(
        (lt_modern / "data" / "avatars" / "host_modern" / "args.json").read_text(
            encoding="utf-8"
        )
    )
    assert modern_args["file"] == str(fake_video.resolve())
    assert modern_args["avatar_id"] == "host_modern"
    assert modern_args["save_path"] == str(lt_modern / "data" / "avatars")
    assert modern_args["version"] == "v15"
    assert modern_args["bbox_shift"] == 3

    # 2. Legacy LiveTalking/genavatar_musetalk.py (--video_path, --avatar_id, --bbox_shift)
    lt_legacy = tmp_path / "LiveTalkingLegacy"
    legacy_script = lt_legacy / "genavatar_musetalk.py"
    legacy_script.parent.mkdir(parents=True, exist_ok=True)
    legacy_script.write_text(
        """
import argparse
import json
import pickle
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--video_path", required=True)
parser.add_argument("--avatar_id", required=True)
parser.add_argument("--bbox_shift", type=int, default=0)
args = parser.parse_args()

avatar_dir = Path("data") / "avatars" / args.avatar_id
full_imgs = avatar_dir / "full_imgs"
full_imgs.mkdir(parents=True, exist_ok=True)
(full_imgs / "00000000.png").write_bytes(b"PNG_LEGACY")
with (avatar_dir / "coords.pkl").open("wb") as fh:
    pickle.dump([(0, 0, 10, 10)], fh)
(avatar_dir / "args.json").write_text(
    json.dumps(vars(args)), encoding="utf-8"
)
""",
        encoding="utf-8",
    )

    legacy_info = preprocess_video.run_genavatar(
        fake_video,
        avatar_id="host_legacy",
        livetalking_dir=lt_legacy,
        bbox_shift=-2,
    )
    assert legacy_info["script_path"] == str(legacy_script)
    assert legacy_info["has_coords_pkl"] is True
    assert legacy_info["full_imgs_count"] == 1

    legacy_args = json.loads(
        (lt_legacy / "data" / "avatars" / "host_legacy" / "args.json").read_text(
            encoding="utf-8"
        )
    )
    assert legacy_args["video_path"] == str(fake_video.resolve())
    assert legacy_args["avatar_id"] == "host_legacy"
    assert legacy_args["bbox_shift"] == -2


# ---------------------------------------------------------------------------
# 4. notebooks/colab_livestream_demo.ipynb — JSON, 8 cells, AST & markers
# ---------------------------------------------------------------------------


def test_colab_notebook_structure_ast_and_required_markers() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "colab_livestream_demo.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb.get("metadata", {}).get("accelerator") == "GPU"

    cells = nb["cells"]
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(code_cells) == 8, f"Expected exactly 8 code cells, got {len(code_cells)}"

    # Unique cell IDs
    cell_ids = [c.get("id") for c in cells]
    assert all(cell_ids) and len(cell_ids) == len(set(cell_ids))

    combined_code_parts: list[str] = []
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        combined_code_parts.append(src)

        # Strip IPython `!` and `%` magic lines before Python AST parsing
        cleaned_lines = [
            "" if line.lstrip().startswith(("!", "%")) else line
            for line in src.splitlines()
        ]
        cleaned_src = "\n".join(cleaned_lines)
        try:
            ast.parse(cleaned_src)
        except SyntaxError as exc:
            pytest.fail(f"Cell {idx} failed Python AST parse: {exc}")

    all_code = "\n".join(combined_code_parts)
    required_markers = [
        "nvidia-smi",
        "MyDrive/ai-livestream-cache",
        "lipku/LiveTalking",
        "openmim",
        "musetalkV15",
        "preprocess_video.py",
        "voice.tts_service:app",
        "8010",
        "cloudflared",
        "host_vn_01",
        "user_clone",
        "8001",
    ]
    for marker in required_markers:
        assert marker in all_code, f"Notebook missing required marker: {marker!r}"

    # Verify Colab daemon & environment isolation fixes in Cells 6, 7, 8
    cell6_src = "".join(code_cells[5].get("source", []))
    assert 'shutil.which("python3")' in cell6_src
    assert "/tmp/hf_cache" in cell6_src
    assert "HF_HUB_CACHE" in cell6_src
    assert "start_new_session=True" in cell6_src
    assert "stdin=subprocess.DEVNULL" in cell6_src
    assert "close_fds=True" in cell6_src

    cell7_src = "".join(code_cells[6].get("source", []))
    assert "/content/envs/livetalking/bin/python" in cell7_src
    assert "start_new_session=True" in cell7_src
    assert "stdin=subprocess.DEVNULL" in cell7_src
    assert "close_fds=True" in cell7_src

    cell8_src = "".join(code_cells[7].get("source", []))
    assert cell8_src.count("start_new_session=True") >= 2
    assert cell8_src.count("stdin=subprocess.DEVNULL") >= 2
    assert cell8_src.count("close_fds=True") >= 2


# ---------------------------------------------------------------------------
# 5. avatar/requirements-avatar.txt & data/avatar_ref/README.md
# ---------------------------------------------------------------------------


def test_avatar_requirements_and_readme_content() -> None:
    req_path = PROJECT_ROOT / "avatar" / "requirements-avatar.txt"
    assert req_path.is_file()
    req_text = req_path.read_text(encoding="utf-8").lower()
    for pkg in (
        "openmim",
        "mmengine",
        "mmcv",
        "mmdet",
        "mmpose",
        "aiortc",
        "aiohttp",
        "resampy",
        "diffusers",
        "transformers",
        "accelerate",
        "einops",
    ):
        assert pkg in req_text, f"avatar/requirements-avatar.txt missing {pkg!r}"

    readme_path = PROJECT_ROOT / "data" / "avatar_ref" / "README.md"
    assert readme_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    for token in (
        "raw_host.mp4",
        "processed_host_25fps.mp4",
        "host_vn_01",
        "25 FPS",
        "720p",
        "-an",
        "preprocess_video.py",
        "--run_genavatar",
        "±15°",
        "60",
    ):
        assert token in readme_text, f"data/avatar_ref/README.md missing {token!r}"
