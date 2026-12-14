"""Phase 4 FastAPI Orchestrator (:8080) for AI Livestream MVP.

Runs lightweight on MacBook to:
- Serve the Web Control UI (`web/index.html`, `web/app.js`, `/static`)
- Proxy WebRTC signaling, TTS speech, and interrupt commands to Google Colab
  tunnels (eliminating browser CORS issues)
- Call Google Gemini (`google-genai` SDK) for live Vietnamese comment replies
  with exponential-backoff 429 retries and TTS-safe text sanitization.

Run:
    uvicorn orchestrator.llm_responder:app --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
import os
import re
import time
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Union
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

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
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

logger = logging.getLogger("orchestrator.llm_responder")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "app_config.yaml"
DEFAULT_WEB_DIR = PROJECT_ROOT / "web"

DEFAULT_SYSTEM_PROMPT = (
    "Bạn là host livestream người Việt thân thiện, năng lượng tích cực và tự nhiên. "
    "Trả lời ngắn gọn từ 1 đến 3 câu (tối đa 45 từ) bằng tiếng Việt có dấu chuẩn, "
    "xưng hô tự nhiên (mình/bạn). TUYỆT ĐỐI KHÔNG dùng ký tự markdown (*, #, -, `), "
    "KHÔNG dùng emoji hay ký hiệu đặc biệt vì văn bản sẽ được đọc trực tiếp bằng AI giọng nói. "
    "Luôn giữ nhịp giao tiếp gần gũi như đang nói chuyện trực tiếp với khán giả."
)

DEFAULT_STUN_SERVERS: list[dict[str, Any]] = [
    {
        "urls": [
            "stun:stun.l.google.com:19302",
            "stun:stun1.l.google.com:19302",
        ]
    }
]

_PLACEHOLDER_API_KEYS = {
    "",
    "your_gemini_api_key_here",
    "changeme",
    "placeholder",
}

# Pre-compiled regexes for sanitize_llm_reply
_RE_CODE_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\n?|```")
_RE_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RE_HEADING = re.compile(r"(?m)^\s*#{1,6}\s*")
_RE_BLOCKQUOTE = re.compile(r"(?m)^\s*>\s*")
_RE_LIST_BULLET = re.compile(r"(?m)^\s*(?:[-*+•]|(?:\d+[.)]))\s+")
_RE_INLINE_MD = re.compile(r"[*_`~#]+")
_RE_EMOJI = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F700-\U0001F77F"  # alchemical
    "\U0001F780-\U0001F7FF"  # geometric extended
    "\U0001F800-\U0001F8FF"  # supplemental arrows
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FA6F"  # chess & symbols
    "\U0001FA70-\U0001FAFF"  # symbols & pictographs extended-A
    "\U00002600-\U000026FF"  # misc symbols
    "\U00002700-\U000027BF"  # dingbats
    "\U0000FE0E-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero-width joiner
    "\U000020E3"             # combining enclosing keycap
    "\U0000231A-\U0000231B"  # watch / hourglass
    "\U000023E9-\U000023F3"  # media control symbols
    "\U000023F8-\U000023FA"
    "\U000025AA-\U000025AB"
    "\U000025B6\U000025C0"
    "\U000025FB-\U000025FE"
    "\U00002B05-\U00002B07"
    "\U00002B1B-\U00002B1C"
    "\U00002B50\U00002B55"
    "\U00003030\U0000303D"
    "\U00003297\U00003299"
    "]+",
    flags=re.UNICODE,
)
_RE_WHITESPACE = re.compile(r"\s+")

SessionId = Union[str, int]


def _is_valid_api_key(key: Optional[str]) -> bool:
    cleaned = (key or "").strip()
    return cleaned.lower() not in _PLACEHOLDER_API_KEYS


def _normalize_url(url: Optional[str]) -> str:
    return (url or "").strip().rstrip("/")


def _validate_http_url(url: str, field_name: str) -> str:
    cleaned = _normalize_url(url)
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"{field_name} must start with http:// or https:// and include a valid host"
        )
    return cleaned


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


def build_ice_servers(
    config: Optional[dict[str, Any]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> list[dict[str, Any]]:
    """Build WebRTC ICE servers list from YAML config + optional TURN env vars."""
    cfg = config if config is not None else load_app_config()
    env_map = env if env is not None else os.environ

    webrtc_cfg = cfg.get("webrtc", {}) if isinstance(cfg, dict) else {}
    raw_ice = webrtc_cfg.get("ice_servers")

    servers: list[dict[str, Any]] = []
    if isinstance(raw_ice, list) and raw_ice:
        for entry in raw_ice:
            if isinstance(entry, dict) and entry.get("urls"):
                servers.append(copy.deepcopy(entry))
    if not servers:
        servers = copy.deepcopy(DEFAULT_STUN_SERVERS)

    # Optional TURN override from environment variables takes precedence over YAML turn_server
    env_turn_urls = (env_map.get("TURN_URLS") or "").strip()
    if env_turn_urls:
        url_list = [u.strip() for u in env_turn_urls.split(",") if u.strip()]
        if url_list:
            turn_entry: dict[str, Any] = {
                "urls": url_list[0] if len(url_list) == 1 else url_list
            }
            turn_user = (env_map.get("TURN_USERNAME") or "").strip()
            turn_cred = (env_map.get("TURN_CREDENTIAL") or "").strip()
            if turn_user:
                turn_entry["username"] = turn_user
            if turn_cred:
                turn_entry["credential"] = turn_cred
            servers.append(turn_entry)
        return servers

    # Otherwise check optional YAML `webrtc.turn_server`
    yaml_turn = webrtc_cfg.get("turn_server")
    if isinstance(yaml_turn, dict) and yaml_turn.get("urls"):
        turn_entry = {"urls": copy.deepcopy(yaml_turn["urls"])}
        if yaml_turn.get("username"):
            turn_entry["username"] = str(yaml_turn["username"])
        if yaml_turn.get("credential"):
            turn_entry["credential"] = str(yaml_turn["credential"])
        servers.append(turn_entry)

    return servers


@dataclass
class RuntimeConfig:
    """Mutable runtime state for the MacBook orchestrator."""

    colab_livetalking_url: str = ""
    colab_tts_url: str = ""
    avatar_id: str = "host_vn_01"
    voice_name: str = "user_clone"
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key: str = ""
    llm_temperature: float = 0.7
    llm_max_output_tokens: int = 120
    llm_max_retries: int = 3
    llm_system_prompt: str = DEFAULT_SYSTEM_PROMPT
    ice_servers: list[dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_STUN_SERVERS)
    )

    @classmethod
    def from_sources(
        cls,
        config: Optional[dict[str, Any]] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> "RuntimeConfig":
        cfg = config if config is not None else load_app_config()
        env_map = env if env is not None else os.environ

        project_cfg = cfg.get("project", {}) if isinstance(cfg, dict) else {}
        llm_cfg = cfg.get("llm", {}) if isinstance(cfg, dict) else {}

        return cls(
            colab_livetalking_url=_normalize_url(
                env_map.get("COLAB_LIVETALKING_URL", "")
            ),
            colab_tts_url=_normalize_url(env_map.get("COLAB_TTS_URL", "")),
            avatar_id=str(
                env_map.get("AVATAR_ID") or project_cfg.get("avatar_id") or "host_vn_01"
            ),
            voice_name=str(
                env_map.get("VOICE_NAME") or project_cfg.get("voice_name") or "user_clone"
            ),
            gemini_model=str(
                env_map.get("GEMINI_MODEL") or llm_cfg.get("model") or "gemini-2.5-flash"
            ),
            gemini_api_key=(env_map.get("GEMINI_API_KEY") or "").strip(),
            llm_temperature=float(llm_cfg.get("temperature", 0.7)),
            llm_max_output_tokens=int(llm_cfg.get("max_output_tokens", 120)),
            llm_max_retries=int(llm_cfg.get("max_retries", 3)),
            llm_system_prompt=str(
                llm_cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
            ).strip(),
            ice_servers=build_ice_servers(cfg, env_map),
        )


def sanitize_llm_reply(text: str) -> str:
    """Clean LLM output for Vietnamese TTS: strip markdown & emojis, preserve diacritics."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", str(text))
    cleaned = _RE_CODE_FENCE.sub(" ", cleaned)
    cleaned = _RE_MD_LINK.sub(r"\1", cleaned)
    cleaned = _RE_HEADING.sub("", cleaned)
    cleaned = _RE_BLOCKQUOTE.sub("", cleaned)
    cleaned = _RE_LIST_BULLET.sub("", cleaned)
    cleaned = _RE_INLINE_MD.sub("", cleaned)
    cleaned = _RE_EMOJI.sub("", cleaned)
    cleaned = _RE_WHITESPACE.sub(" ", cleaned).strip()
    return cleaned


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect Gemini HTTP 429 / RESOURCE_EXHAUSTED / rate-limit errors."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val == 429 or str(val) == "429":
            return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "resource_exhausted", "rate limit", "rate_limit", "too many requests")
    )


def _extract_response_text(response: Any) -> str:
    """Extract plain text from a google-genai response or mock response."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    candidates = getattr(response, "candidates", None)
    if candidates:
        parts_text: list[str] = []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) if content else None
            if parts:
                for part in parts:
                    part_text = getattr(part, "text", None)
                    if isinstance(part_text, str):
                        parts_text.append(part_text)
        if parts_text:
            return " ".join(parts_text)
    return ""


class GeminiResponder:
    """Wrapper around official `google-genai` SDK with 429 exponential backoff."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        temperature: float = 0.7,
        max_output_tokens: int = 120,
        max_retries: int = 3,
        base_backoff_sec: float = 0.5,
        sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
        client: Any = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max(1, int(max_retries))
        self.base_backoff_sec = float(base_backoff_sec)
        self._sleep = sleep_fn or asyncio.sleep
        self._client = client

    @property
    def is_configured(self) -> bool:
        return self._client is not None or _is_valid_api_key(self.api_key)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not _is_valid_api_key(self.api_key):
            raise RuntimeError("GEMINI_API_KEY is not configured")
        if genai is None:  # pragma: no cover
            raise RuntimeError("google-genai SDK is not installed")
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _build_config(self) -> Any:
        if genai_types is not None:
            return genai_types.GenerateContentConfig(
                system_instruction=self.system_prompt,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            )
        return {  # pragma: no cover
            "system_instruction": self.system_prompt,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }

    async def _call_once(self, prompt: str) -> str:
        client = self._get_client()
        gen_config = self._build_config()
        generate_fn = client.models.generate_content

        if inspect.iscoroutinefunction(generate_fn):
            response = await generate_fn(
                model=self.model,
                contents=prompt,
                config=gen_config,
            )
        else:
            response = await asyncio.to_thread(
                generate_fn,
                model=self.model,
                contents=prompt,
                config=gen_config,
            )
        return _extract_response_text(response)

    async def generate_reply(self, viewer_name: str, comment: str) -> str:
        """Generate a sanitized Vietnamese reply with exponential backoff on 429."""
        safe_viewer = (viewer_name or "Khán giả").strip() or "Khán giả"
        prompt = f"Khán giả {safe_viewer} bình luận: {comment.strip()}"

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                raw_text = await self._call_once(prompt)
                return sanitize_llm_reply(raw_text)
            except Exception as exc:
                last_exc = exc
                if _is_rate_limit_error(exc) and attempt < self.max_retries - 1:
                    delay = self.base_backoff_sec * (2**attempt)
                    logger.warning(
                        "Gemini rate-limited (attempt %d/%d), retrying in %.2fs: %s",
                        attempt + 1,
                        self.max_retries,
                        delay,
                        exc,
                    )
                    await self._sleep(delay)
                    continue
                raise

        assert last_exc is not None  # pragma: no cover
        raise last_exc  # pragma: no cover


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------


class TunnelConfigRequest(BaseModel):
    colab_livetalking_url: str
    colab_tts_url: str

    @field_validator("colab_livetalking_url")
    @classmethod
    def validate_livetalking_url(cls, value: str) -> str:
        return _validate_http_url(value, "colab_livetalking_url")

    @field_validator("colab_tts_url")
    @classmethod
    def validate_tts_url(cls, value: str) -> str:
        return _validate_http_url(value, "colab_tts_url")


class WebRTCOfferRequest(BaseModel):
    sdp: str = Field(..., min_length=1)
    type: str = Field(default="offer", min_length=1)


class SpeakRequest(BaseModel):
    sessionid: SessionId
    text: str
    interrupt: bool = True

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be blank")
        return cleaned


class CommentRequest(BaseModel):
    sessionid: SessionId
    viewer_name: str = "Khán giả"
    comment: str
    interrupt: bool = True

    @field_validator("comment")
    @classmethod
    def validate_non_blank_comment(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("comment must not be blank")
        return cleaned


class InterruptRequest(BaseModel):
    sessionid: SessionId


# ---------------------------------------------------------------------------
# Helper Probes & Upstream Proxy Calls
# ---------------------------------------------------------------------------


async def _probe_tts(client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
    if not base_url:
        return {
            "online": False,
            "rtt_ms": None,
            "detail": "COLAB_TTS_URL not configured",
        }
    t0 = time.perf_counter()
    try:
        resp = await client.get(f"{base_url}/health", timeout=3.0)
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        try:
            detail: Any = resp.json()
        except ValueError:
            detail = resp.text[:200]
        return {
            "online": 200 <= resp.status_code < 300,
            "rtt_ms": rtt_ms,
            "detail": detail,
        }
    except Exception as exc:
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "online": False,
            "rtt_ms": rtt_ms,
            "detail": str(exc),
        }


async def _probe_livetalking(client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
    if not base_url:
        return {
            "online": False,
            "rtt_ms": None,
            "status_code": None,
        }
    t0 = time.perf_counter()
    try:
        resp = await client.get(f"{base_url}/", timeout=3.0)
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "online": 200 <= resp.status_code < 500,
            "rtt_ms": rtt_ms,
            "status_code": resp.status_code,
        }
    except Exception:
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "online": False,
            "rtt_ms": rtt_ms,
            "status_code": None,
        }


async def _call_speak_vn(
    client: httpx.AsyncClient,
    tts_base_url: str,
    sessionid: SessionId,
    text: str,
    interrupt: bool,
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    try:
        resp = await client.post(
            f"{tts_base_url}/speak_vn",
            json={
                "sessionid": sessionid,
                "text": text,
                "interrupt": interrupt,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream TTS /speak_vn error: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream TTS /speak_vn returned invalid JSON: {exc}",
        ) from exc
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return data, latency_ms


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    runtime_config: Optional[RuntimeConfig] = None,
    llm_client: Optional[Any] = None,
    http_client: Optional[httpx.AsyncClient] = None,
    web_dir: Path = DEFAULT_WEB_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    env: Optional[Mapping[str, str]] = None,
) -> FastAPI:
    """Create the Phase 4 MacBook Orchestrator FastAPI application."""
    cfg = runtime_config or RuntimeConfig.from_sources(
        config=load_app_config(config_path),
        env=env,
    )
    responder = llm_client or GeminiResponder(
        api_key=cfg.gemini_api_key,
        model=cfg.gemini_model,
        system_prompt=cfg.llm_system_prompt,
        temperature=cfg.llm_temperature,
        max_output_tokens=cfg.llm_max_output_tokens,
        max_retries=cfg.llm_max_retries,
    )
    owns_http_client = http_client is None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if owns_http_client:
            application.state.http_client = httpx.AsyncClient(follow_redirects=True)
        else:
            application.state.http_client = http_client
        try:
            yield
        finally:
            if owns_http_client and getattr(application.state, "http_client", None):
                await application.state.http_client.aclose()

    application = FastAPI(
        title="AI Livestream MVP — Phase 4 Orchestrator",
        version="0.4.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.runtime_config = cfg
    application.state.llm_client = responder
    application.state.http_client = http_client
    application.state.web_dir = web_dir

    def _get_runtime(request: Request) -> RuntimeConfig:
        return request.app.state.runtime_config

    def _get_http_client(request: Request) -> httpx.AsyncClient:
        client = getattr(request.app.state, "http_client", None)
        if client is None:
            client = httpx.AsyncClient(follow_redirects=True)
            request.app.state.http_client = client
        return client

    def _get_llm(request: Request) -> Any:
        return request.app.state.llm_client

    def _is_gemini_configured(request: Request) -> bool:
        llm = _get_llm(request)
        if hasattr(llm, "is_configured"):
            return bool(llm.is_configured)
        return _is_valid_api_key(_get_runtime(request).gemini_api_key)

    # --- Static UI Routes ---

    @application.get("/", include_in_schema=False)
    async def serve_index(request: Request) -> FileResponse:
        index_path = Path(request.app.state.web_dir) / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="web/index.html not found",
            )
        return FileResponse(str(index_path), media_type="text/html; charset=utf-8")

    @application.get("/app.js", include_in_schema=False)
    async def serve_app_js(request: Request) -> FileResponse:
        js_path = Path(request.app.state.web_dir) / "app.js"
        if not js_path.is_file():
            raise HTTPException(status_code=404, detail="web/app.js not found")
        return FileResponse(
            str(js_path), media_type="application/javascript; charset=utf-8"
        )

    if web_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(web_dir)),
            name="static",
        )

    # --- API Endpoints ---

    @application.get("/api/config")
    async def get_config(request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        return {
            "colab_livetalking_url": rt.colab_livetalking_url,
            "colab_tts_url": rt.colab_tts_url,
            "avatar_id": rt.avatar_id,
            "voice_name": rt.voice_name,
            "gemini_model": rt.gemini_model,
            "gemini_configured": _is_gemini_configured(request),
            "ice_servers": copy.deepcopy(rt.ice_servers),
        }

    @application.post("/api/config/tunnel")
    async def update_tunnel_config(
        payload: TunnelConfigRequest, request: Request
    ) -> dict[str, Any]:
        rt = _get_runtime(request)
        rt.colab_livetalking_url = payload.colab_livetalking_url
        rt.colab_tts_url = payload.colab_tts_url
        return {
            "ok": True,
            "colab_livetalking_url": rt.colab_livetalking_url,
            "colab_tts_url": rt.colab_tts_url,
        }

    @application.get("/api/status")
    async def get_status(request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        client = _get_http_client(request)
        tts_status, livetalking_status = await asyncio.gather(
            _probe_tts(client, rt.colab_tts_url),
            _probe_livetalking(client, rt.colab_livetalking_url),
        )
        return {
            "tts": tts_status,
            "livetalking": livetalking_status,
            "gemini_configured": _is_gemini_configured(request),
            "colab_tts_url": rt.colab_tts_url,
            "colab_livetalking_url": rt.colab_livetalking_url,
        }

    @application.post("/api/webrtc/offer")
    async def webrtc_offer(
        payload: WebRTCOfferRequest, request: Request
    ) -> dict[str, Any]:
        rt = _get_runtime(request)
        if not rt.colab_livetalking_url:
            raise HTTPException(
                status_code=400,
                detail="COLAB_LIVETALKING_URL is not configured",
            )
        client = _get_http_client(request)
        try:
            resp = await client.post(
                f"{rt.colab_livetalking_url}/offer",
                json={"sdp": payload.sdp, "type": payload.type},
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LiveTalking /offer error: {exc}",
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LiveTalking /offer returned invalid JSON: {exc}",
            ) from exc

        if not isinstance(data, dict) or "sdp" not in data or "sessionid" not in data:
            raise HTTPException(
                status_code=502,
                detail="Upstream LiveTalking /offer response missing sdp or sessionid",
            )

        return {
            "sdp": data["sdp"],
            "type": data.get("type", "answer"),
            "sessionid": data["sessionid"],
        }

    @application.post("/api/speak")
    async def speak(payload: SpeakRequest, request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        if not rt.colab_tts_url:
            raise HTTPException(
                status_code=400,
                detail="COLAB_TTS_URL is not configured",
            )
        client = _get_http_client(request)
        tts_response, latency_ms = await _call_speak_vn(
            client=client,
            tts_base_url=rt.colab_tts_url,
            sessionid=payload.sessionid,
            text=payload.text,
            interrupt=payload.interrupt,
        )
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "tts_response": tts_response,
        }

    @application.post("/api/comment")
    async def comment(payload: CommentRequest, request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        if not rt.colab_tts_url:
            raise HTTPException(
                status_code=400,
                detail="COLAB_TTS_URL is not configured",
            )
        llm = _get_llm(request)
        if hasattr(llm, "is_configured") and not llm.is_configured:
            raise HTTPException(
                status_code=503,
                detail="GEMINI_API_KEY is not configured",
            )

        total_t0 = time.perf_counter()
        llm_t0 = time.perf_counter()
        try:
            raw_reply = await llm.generate_reply(payload.viewer_name, payload.comment)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini LLM error: {exc}",
            ) from exc
        reply_text = sanitize_llm_reply(raw_reply)
        llm_ms = round((time.perf_counter() - llm_t0) * 1000.0, 2)

        if not reply_text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty reply",
            )

        client = _get_http_client(request)
        tts_response, tts_ms = await _call_speak_vn(
            client=client,
            tts_base_url=rt.colab_tts_url,
            sessionid=payload.sessionid,
            text=reply_text,
            interrupt=payload.interrupt,
        )
        total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)

        return {
            "ok": True,
            "viewer_name": payload.viewer_name,
            "comment": payload.comment,
            "reply_text": reply_text,
            "llm_ms": llm_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
            "tts_response": tts_response,
        }

    @application.post("/api/interrupt")
    async def interrupt(payload: InterruptRequest, request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        if not rt.colab_livetalking_url:
            raise HTTPException(
                status_code=400,
                detail="COLAB_LIVETALKING_URL is not configured",
            )
        client = _get_http_client(request)
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{rt.colab_livetalking_url}/interrupt_talk",
                json={"sessionid": payload.sessionid},
                timeout=10.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LiveTalking /interrupt_talk error: {exc}",
            ) from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "status_code": resp.status_code,
        }

    return application


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    host = os.getenv("LOCAL_HOST", "127.0.0.1")
    port = int(os.getenv("LOCAL_PORT", "8080"))
    uvicorn.run("orchestrator.llm_responder:app", host=host, port=port, reload=False)
