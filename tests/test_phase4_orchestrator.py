"""Unit & API contract tests for Phase 4 Backend Orchestrator (`orchestrator/llm_responder.py`)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pytest
from fastapi.testclient import TestClient

from orchestrator.llm_responder import (
    GeminiResponder,
    RuntimeConfig,
    build_ice_servers,
    create_app,
    sanitize_llm_reply,
)


# ---------------------------------------------------------------------------
# Helpers & Mocks
# ---------------------------------------------------------------------------


class FakeGenAIResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeRateLimitError(Exception):
    def __init__(self, message: str = "429 RESOURCE_EXHAUSTED", code: int = 429) -> None:
        super().__init__(message)
        self.code = code


class FakeGenAIModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._outcomes:
            return FakeGenAIResponse("Chào bạn nhé!")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeGenAIResponse(str(outcome))


class FakeGenAIClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = FakeGenAIModels(outcomes)


class StubLLMClient:
    """Minimal injectable responder for endpoint contract tests."""

    def __init__(
        self,
        reply: str = "**Chào** bạn *Minh* nhé! 🔥🎉 Cảm ơn đã ghé livestream.",
        configured: bool = True,
        error: Exception | None = None,
    ) -> None:
        self.reply = reply
        self.is_configured = configured
        self.error = error
        self.calls: list[tuple[str, str]] = []

    async def generate_reply(self, viewer_name: str, comment: str) -> str:
        self.calls.append((viewer_name, comment))
        if self.error is not None:
            raise self.error
        return self.reply


def _make_mock_http_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---------------------------------------------------------------------------
# 1. sanitize_llm_reply
# ---------------------------------------------------------------------------


def test_sanitize_llm_reply_strips_markdown_and_emojis_preserves_vietnamese() -> None:
    raw = (
        "### **Xin chào** _bạn yêu_! 🔥✨😊\n"
        "- Hôm nay áo `polo` giảm giá 20-30%, chỉ còn **280.000 đồng**.\n"
        "- Xem thêm tại [link sản phẩm](https://example.com) nhé! ❤️🇻🇳\n"
        "  Cảm ơn bạn đã ủng hộ   livestream!  "
    )
    cleaned = sanitize_llm_reply(raw)

    assert "*" not in cleaned
    assert "#" not in cleaned
    assert "`" not in cleaned
    assert "_" not in cleaned
    assert "🔥" not in cleaned
    assert "😊" not in cleaned
    assert "🇻🇳" not in cleaned
    assert "https://example.com" not in cleaned
    assert "  " not in cleaned

    # Vietnamese diacritics & punctuation preserved
    assert "Xin chào bạn yêu!" in cleaned
    assert "Hôm nay áo polo giảm giá 20-30%, chỉ còn 280.000 đồng." in cleaned
    assert "Xem thêm tại link sản phẩm nhé!" in cleaned
    assert "Cảm ơn bạn đã ủng hộ livestream!" in cleaned


def test_sanitize_llm_reply_handles_empty_and_code_blocks() -> None:
    assert sanitize_llm_reply("") == ""
    assert sanitize_llm_reply("   \n\t  ") == ""
    assert sanitize_llm_reply("```python\nChào buổi sáng!\n```") == "Chào buổi sáng!"


# ---------------------------------------------------------------------------
# 2. Gemini 429 retry backoff
# ---------------------------------------------------------------------------


def test_gemini_responder_retries_on_429_with_exponential_backoff() -> None:
    fake_client = FakeGenAIClient(
        outcomes=[
            FakeRateLimitError("429 RESOURCE_EXHAUSTED", code=429),
            RuntimeError("quota exceeded: RESOURCE_EXHAUSTED"),
            "**Chào bạn** nhé! 🎉 Cảm ơn đã bình luận.",
        ]
    )
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    responder = GeminiResponder(
        api_key="test-key",
        model="gemini-2.5-flash",
        max_retries=3,
        base_backoff_sec=0.25,
        sleep_fn=fake_sleep,
        client=fake_client,
    )

    reply = asyncio.run(responder.generate_reply("Lan Anh", "Áo này giá bao nhiêu?"))

    assert reply == "Chào bạn nhé! Cảm ơn đã bình luận."
    assert len(fake_client.models.calls) == 3
    assert sleep_delays == [0.25, 0.5]
    assert fake_client.models.calls[0]["model"] == "gemini-2.5-flash"
    assert "Lan Anh" in fake_client.models.calls[0]["contents"]


def test_gemini_responder_raises_after_exhausting_retries() -> None:
    fake_client = FakeGenAIClient(
        outcomes=[
            FakeRateLimitError("429 RESOURCE_EXHAUSTED"),
            FakeRateLimitError("429 RESOURCE_EXHAUSTED"),
            FakeRateLimitError("429 RESOURCE_EXHAUSTED"),
        ]
    )
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    responder = GeminiResponder(
        api_key="test-key",
        max_retries=3,
        base_backoff_sec=0.1,
        sleep_fn=fake_sleep,
        client=fake_client,
    )

    with pytest.raises(FakeRateLimitError):
        asyncio.run(responder.generate_reply("Minh", "Test 429"))

    assert len(fake_client.models.calls) == 3
    assert sleep_delays == [0.1, 0.2]


def test_gemini_responder_does_not_retry_non_rate_limit_error() -> None:
    fake_client = FakeGenAIClient(outcomes=[ValueError("Invalid argument")])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    responder = GeminiResponder(
        api_key="test-key",
        max_retries=3,
        base_backoff_sec=0.1,
        sleep_fn=fake_sleep,
        client=fake_client,
    )

    with pytest.raises(ValueError, match="Invalid argument"):
        asyncio.run(responder.generate_reply("Minh", "Test error"))

    assert len(fake_client.models.calls) == 1
    assert sleep_delays == []


# ---------------------------------------------------------------------------
# 3. GET /api/config & TURN_URLS injection
# ---------------------------------------------------------------------------


def test_get_config_includes_yaml_defaults_and_turn_env_injection() -> None:
    env = {
        "COLAB_LIVETALKING_URL": "https://lt-demo.trycloudflare.com/",
        "COLAB_TTS_URL": "https://tts-demo.trycloudflare.com/",
        "GEMINI_API_KEY": "real-api-key-123",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "TURN_URLS": "turn:a.relay.metered.ca:80,turns:a.relay.metered.ca:443",
        "TURN_USERNAME": "demo_user",
        "TURN_CREDENTIAL": "demo_pass",
    }
    app = create_app(env=env, llm_client=StubLLMClient(configured=True))

    with TestClient(app) as client:
        resp = client.get("/api/config")
        assert resp.status_code == 200
        data = resp.json()

    assert data["colab_livetalking_url"] == "https://lt-demo.trycloudflare.com"
    assert data["colab_tts_url"] == "https://tts-demo.trycloudflare.com"
    assert data["avatar_id"] == "host_vn_01"
    assert data["voice_name"] == "user_clone"
    assert data["gemini_model"] == "gemini-2.5-flash"
    assert data["gemini_configured"] is True

    ice_servers = data["ice_servers"]
    assert len(ice_servers) == 2
    assert "stun:stun.l.google.com:19302" in ice_servers[0]["urls"]
    assert ice_servers[1] == {
        "urls": ["turn:a.relay.metered.ca:80", "turns:a.relay.metered.ca:443"],
        "username": "demo_user",
        "credential": "demo_pass",
    }


def test_build_ice_servers_from_yaml_turn_server() -> None:
    cfg = {
        "webrtc": {
            "ice_servers": [{"urls": ["stun:stun.l.google.com:19302"]}],
            "turn_server": {
                "urls": "turn:turn.example.com:3478",
                "username": "u1",
                "credential": "p1",
            },
        }
    }
    servers = build_ice_servers(config=cfg, env={})
    assert len(servers) == 2
    assert servers[1] == {
        "urls": "turn:turn.example.com:3478",
        "username": "u1",
        "credential": "p1",
    }


# ---------------------------------------------------------------------------
# 4. POST /api/config/tunnel
# ---------------------------------------------------------------------------


def test_update_tunnel_config_valid_and_invalid() -> None:
    app = create_app(env={}, llm_client=StubLLMClient(configured=False))

    with TestClient(app) as client:
        # Valid update strips trailing slashes
        resp = client.post(
            "/api/config/tunnel",
            json={
                "colab_livetalking_url": "https://new-lt.trycloudflare.com/",
                "colab_tts_url": "http://127.0.0.1:8001/",
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {
            "ok": True,
            "colab_livetalking_url": "https://new-lt.trycloudflare.com",
            "colab_tts_url": "http://127.0.0.1:8001",
        }

        # Live runtime config reflects update immediately
        cfg_resp = client.get("/api/config")
        assert cfg_resp.json()["colab_livetalking_url"] == "https://new-lt.trycloudflare.com"
        assert cfg_resp.json()["colab_tts_url"] == "http://127.0.0.1:8001"

        # Invalid URLs rejected with 422
        for bad_payload in [
            {"colab_livetalking_url": "", "colab_tts_url": "https://ok.example.com"},
            {"colab_livetalking_url": "ftp://bad.example.com", "colab_tts_url": "https://ok.example.com"},
            {"colab_livetalking_url": "https://ok.example.com", "colab_tts_url": "not-a-url"},
            {"colab_livetalking_url": "https://", "colab_tts_url": "https://ok.example.com"},
        ]:
            bad_resp = client.post("/api/config/tunnel", json=bad_payload)
            assert bad_resp.status_code == 422


# ---------------------------------------------------------------------------
# 5. GET /api/status (online + offline graceful handling)
# ---------------------------------------------------------------------------


def test_get_status_online() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://tts.example.com/health":
            return httpx.Response(200, json={"status": "ok", "engine": "vieneu"})
        if str(request.url) == "https://lt.example.com/":
            return httpx.Response(200, text="LiveTalking OK")
        return httpx.Response(404)

    rt = RuntimeConfig(
        colab_livetalking_url="https://lt.example.com",
        colab_tts_url="https://tts.example.com",
    )
    app = create_app(
        runtime_config=rt,
        llm_client=StubLLMClient(configured=True),
        http_client=_make_mock_http_client(handler),
    )

    with TestClient(app) as client:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()

    assert data["tts"]["online"] is True
    assert isinstance(data["tts"]["rtt_ms"], float)
    assert data["tts"]["detail"] == {"status": "ok", "engine": "vieneu"}
    assert data["livetalking"]["online"] is True
    assert isinstance(data["livetalking"]["rtt_ms"], float)
    assert data["livetalking"]["status_code"] == 200
    assert data["gemini_configured"] is True
    assert data["colab_tts_url"] == "https://tts.example.com"
    assert data["colab_livetalking_url"] == "https://lt.example.com"


def test_get_status_offline_and_empty_urls_never_crash() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    # Case A: unreachable upstream
    rt_unreachable = RuntimeConfig(
        colab_livetalking_url="https://dead-lt.example.com",
        colab_tts_url="https://dead-tts.example.com",
    )
    app_unreachable = create_app(
        runtime_config=rt_unreachable,
        llm_client=StubLLMClient(configured=False),
        http_client=_make_mock_http_client(failing_handler),
    )
    with TestClient(app_unreachable) as client:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["tts"]["online"] is False
        assert data["livetalking"]["online"] is False
        assert data["livetalking"]["status_code"] is None
        assert data["gemini_configured"] is False

    # Case B: empty URLs
    rt_empty = RuntimeConfig(colab_livetalking_url="", colab_tts_url="")
    app_empty = create_app(
        runtime_config=rt_empty,
        llm_client=StubLLMClient(configured=False),
        http_client=_make_mock_http_client(failing_handler),
    )
    with TestClient(app_empty) as client:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["tts"]["online"] is False
        assert data["tts"]["rtt_ms"] is None
        assert data["livetalking"]["online"] is False
        assert data["livetalking"]["rtt_ms"] is None


# ---------------------------------------------------------------------------
# 6. POST /api/webrtc/offer (UUID str + int sessionid + errors)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sessionid_val", ["550e8400-e29b-41d4-a716-446655440000", 123456])
def test_webrtc_offer_preserves_sessionid_type(sessionid_val: str | int) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://lt.example.com/offer"
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "sdp": "v=0\r\no=- 123 2 IN IP4 127.0.0.1\r\n",
                "type": "answer",
                "sessionid": sessionid_val,
            },
        )

    rt = RuntimeConfig(colab_livetalking_url="https://lt.example.com")
    app = create_app(
        runtime_config=rt,
        llm_client=StubLLMClient(),
        http_client=_make_mock_http_client(handler),
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/webrtc/offer",
            json={"sdp": "v=0\r\noffer-sdp", "type": "offer"},
        )
        assert resp.status_code == 200
        data = resp.json()

    assert captured == [{"sdp": "v=0\r\noffer-sdp", "type": "offer"}]
    assert data["type"] == "answer"
    assert data["sdp"].startswith("v=0")
    assert data["sessionid"] == sessionid_val
    assert type(data["sessionid"]) is type(sessionid_val)


def test_webrtc_offer_unconfigured_and_upstream_failure() -> None:
    app_unconfigured = create_app(
        runtime_config=RuntimeConfig(colab_livetalking_url=""),
        llm_client=StubLLMClient(),
    )
    with TestClient(app_unconfigured) as client:
        resp = client.post("/api/webrtc/offer", json={"sdp": "v=0", "type": "offer"})
        assert resp.status_code == 400

    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    app_bad = create_app(
        runtime_config=RuntimeConfig(colab_livetalking_url="https://lt.example.com"),
        llm_client=StubLLMClient(),
        http_client=_make_mock_http_client(bad_handler),
    )
    with TestClient(app_bad) as client:
        resp = client.post("/api/webrtc/offer", json={"sdp": "v=0", "type": "offer"})
        assert resp.status_code == 502


# ---------------------------------------------------------------------------
# 7. POST /api/speak (Mode 1)
# ---------------------------------------------------------------------------


def test_speak_proxies_to_speak_vn_and_returns_latency() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://tts.example.com/speak_vn"
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"ok": True, "sessionid": "sess-01", "ttfa_ms": 180.5},
        )

    rt = RuntimeConfig(colab_tts_url="https://tts.example.com")
    app = create_app(
        runtime_config=rt,
        llm_client=StubLLMClient(),
        http_client=_make_mock_http_client(handler),
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/speak",
            json={
                "sessionid": "sess-01",
                "text": "  Xin chào cả nhà đến với buổi livestream hôm nay!  ",
                "interrupt": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()

    assert data["ok"] is True
    assert isinstance(data["latency_ms"], float)
    assert data["tts_response"]["ttfa_ms"] == 180.5
    assert captured == [
        {
            "sessionid": "sess-01",
            "text": "Xin chào cả nhà đến với buổi livestream hôm nay!",
            "interrupt": True,
        }
    ]


def test_speak_rejects_blank_text_and_unconfigured_url() -> None:
    rt = RuntimeConfig(colab_tts_url="https://tts.example.com")
    app = create_app(runtime_config=rt, llm_client=StubLLMClient())
    with TestClient(app) as client:
        resp = client.post(
            "/api/speak",
            json={"sessionid": 1, "text": "   ", "interrupt": True},
        )
        assert resp.status_code == 422

    app_no_url = create_app(
        runtime_config=RuntimeConfig(colab_tts_url=""),
        llm_client=StubLLMClient(),
    )
    with TestClient(app_no_url) as client:
        resp = client.post(
            "/api/speak",
            json={"sessionid": 1, "text": "Chào bạn", "interrupt": True},
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# 8. POST /api/comment (Mode 2: Gemini -> sanitize -> /speak_vn)
# ---------------------------------------------------------------------------


def test_comment_calls_gemini_sanitizes_and_proxies_to_speak_vn() -> None:
    captured_tts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://tts.example.com/speak_vn"
        captured_tts.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "audio_bytes": 32000})

    stub_llm = StubLLMClient(
        reply="### **Chào bạn Hùng!** 🔥\n- Sản phẩm này đang giảm giá `20%` nhé! 😊"
    )
    rt = RuntimeConfig(colab_tts_url="https://tts.example.com")
    app = create_app(
        runtime_config=rt,
        llm_client=stub_llm,
        http_client=_make_mock_http_client(handler),
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/comment",
            json={
                "sessionid": 99,
                "viewer_name": "Hùng",
                "comment": "Sản phẩm này có giảm giá không shop?",
                "interrupt": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()

    expected_clean = "Chào bạn Hùng! Sản phẩm này đang giảm giá 20% nhé!"
    assert stub_llm.calls == [("Hùng", "Sản phẩm này có giảm giá không shop?")]
    assert data["ok"] is True
    assert data["viewer_name"] == "Hùng"
    assert data["comment"] == "Sản phẩm này có giảm giá không shop?"
    assert data["reply_text"] == expected_clean
    assert isinstance(data["llm_ms"], float)
    assert isinstance(data["tts_ms"], float)
    assert isinstance(data["total_ms"], float)
    assert data["tts_response"] == {"ok": True, "audio_bytes": 32000}

    assert captured_tts == [
        {
            "sessionid": 99,
            "text": expected_clean,
            "interrupt": False,
        }
    ]


def test_comment_rejects_unconfigured_gemini() -> None:
    rt = RuntimeConfig(colab_tts_url="https://tts.example.com")
    app = create_app(
        runtime_config=rt,
        llm_client=StubLLMClient(configured=False),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/comment",
            json={"sessionid": "s1", "comment": "Hello shop"},
        )
        assert resp.status_code == 503


# ---------------------------------------------------------------------------
# 9. POST /api/interrupt
# ---------------------------------------------------------------------------


def test_interrupt_proxies_to_livetalking() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://lt.example.com/interrupt_talk"
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"code": 0})

    rt = RuntimeConfig(colab_livetalking_url="https://lt.example.com")
    app = create_app(
        runtime_config=rt,
        llm_client=StubLLMClient(),
        http_client=_make_mock_http_client(handler),
    )

    with TestClient(app) as client:
        resp = client.post("/api/interrupt", json={"sessionid": "uuid-abc"})
        assert resp.status_code == 200
        data = resp.json()

    assert captured == [{"sessionid": "uuid-abc"}]
    assert data["ok"] is True
    assert data["status_code"] == 200
    assert isinstance(data["latency_ms"], float)


# ---------------------------------------------------------------------------
# 10. Static UI routes (/, /app.js, /static/app.js)
# ---------------------------------------------------------------------------


def test_static_ui_routes_serve_index_and_js(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><h1>MVP</h1>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log('ok');", encoding="utf-8")

    app = create_app(web_dir=tmp_path, llm_client=StubLLMClient())
    with TestClient(app) as client:
        idx = client.get("/")
        assert idx.status_code == 200
        assert "<h1>MVP</h1>" in idx.text

        js_root = client.get("/app.js")
        assert js_root.status_code == 200
        assert "console.log('ok');" in js_root.text

        js_static = client.get("/static/app.js")
        assert js_static.status_code == 200
        assert "console.log('ok');" in js_static.text
