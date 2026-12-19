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
import json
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

try:
    from orchestrator.policy_guardrail import sanitize_for_tiktok
except ImportError:
    try:
        from policy_guardrail import sanitize_for_tiktok  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        def sanitize_for_tiktok(text: str) -> Any:  # type: ignore[misc]
            return text

try:
    from orchestrator.tiktok_listener import LiveEvent, TikTokLiveBridge
except ImportError:
    try:
        from tiktok_listener import LiveEvent, TikTokLiveBridge  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        LiveEvent = None  # type: ignore[assignment,misc]
        TikTokLiveBridge = None  # type: ignore[assignment,misc]

try:
    from orchestrator.motion_controller import AntiLoopMotionController
except ImportError:
    try:
        from motion_controller import AntiLoopMotionController  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        AntiLoopMotionController = None  # type: ignore[assignment,misc]

try:
    from orchestrator.obs_bridge import OBSBridge
except ImportError:
    try:
        from obs_bridge import OBSBridge  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        OBSBridge = None  # type: ignore[assignment,misc]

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

DEFAULT_GESTURES: dict[str, int] = {
    "idle": 1,
    "greet": 2,
    "excited": 3,
    "point_product": 4,
    "hold_product": 5,
}

DEFAULT_TIKTOK_CONFIG: dict[str, Any] = {
    "enabled": False,
    "unique_id": "",
    "gift_interrupt_diamonds": 10,
    "ai_disclosure_text": "AI Host • Phát trực tiếp bằng AI",
}

DEFAULT_MOTION_CONFIG: dict[str, Any] = {
    "anti_loop_enabled": True,
    "idle_pool": [1, 11, 12],
    "transition_mode": "crossfade",
    "transition_frames": 5,
    "idle_switch_min_sec": 7.0,
    "idle_switch_max_sec": 14.0,
    "micro_speed_jitter": 0.04,
}

DEFAULT_OBS_CONFIG: dict[str, Any] = {
    "enabled": False,
    "host": "127.0.0.1",
    "port": 4455,
    "password": "",
    "scene_name": "MainLive",
    "sources": {
        "product_card": "ProductCardOverlay",
        "promo_banner": "PromoBannerOverlay",
    },
}

DEFAULT_IDLE_SCRIPT_CONFIG: dict[str, Any] = {
    "enabled": False,
    "interval_sec": 20.0,
    "lines": [
        "Chào mừng cả nhà đến với phiên livestream hôm nay, bạn cần tư vấn sản phẩm nào cứ bình luận bên dưới nhé.",
        "Sản phẩm đang có ưu đãi trực tiếp trong giỏ hàng TikTok Shop, cả nhà bấm vào xem chi tiết nha.",
        "Bạn nào đang quan tâm màu sắc hay kích cỡ cứ nhắn bình luận để mình hỗ trợ ngay nhé.",
    ],
}

STRUCTURED_OUTPUT_INSTRUCTION = (
    "Trả về DUY NHẤT một JSON object hợp lệ (không markdown, không giải thích thêm) với 4 khóa: "
    '{"speech_text": "<câu nói tiếng Việt tự nhiên, không markdown/emoji>", '
    '"emotion": "<neutral|happy|excited|empathetic>", '
    '"gesture_id": "<idle|greet|excited|point_product|hold_product>", '
    '"obs_action": "<none|show_product|zoom_in|switch_scene>"}.'
)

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
    gestures: dict[str, int] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_GESTURES)
    )
    tiktok_enabled: bool = False
    tiktok_unique_id: str = ""
    tiktok_gift_interrupt_diamonds: int = 10
    tiktok_ai_disclosure_text: str = "AI Host • Phát trực tiếp bằng AI"
    motion: dict[str, Any] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_MOTION_CONFIG)
    )
    obs: dict[str, Any] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_OBS_CONFIG)
    )
    idle_script: dict[str, Any] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_IDLE_SCRIPT_CONFIG)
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
        raw_gestures = cfg.get("gestures", {}) if isinstance(cfg, dict) else {}
        tiktok_cfg = cfg.get("tiktok", {}) if isinstance(cfg, dict) else {}
        raw_motion = cfg.get("motion", {}) if isinstance(cfg, dict) else {}
        raw_obs = cfg.get("obs", {}) if isinstance(cfg, dict) else {}
        raw_idle_script = cfg.get("idle_script", {}) if isinstance(cfg, dict) else {}

        gestures = copy.deepcopy(DEFAULT_GESTURES)
        if isinstance(raw_gestures, dict):
            for k, v in raw_gestures.items():
                try:
                    gestures[str(k)] = int(v)
                except (TypeError, ValueError):
                    continue

        motion = copy.deepcopy(DEFAULT_MOTION_CONFIG)
        if isinstance(raw_motion, dict):
            motion.update(raw_motion)

        obs_cfg = copy.deepcopy(DEFAULT_OBS_CONFIG)
        if isinstance(raw_obs, dict):
            obs_cfg.update(raw_obs)

        idle_script_cfg = copy.deepcopy(DEFAULT_IDLE_SCRIPT_CONFIG)
        if isinstance(raw_idle_script, dict):
            idle_script_cfg.update(raw_idle_script)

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
            gestures=gestures,
            tiktok_enabled=bool(tiktok_cfg.get("enabled", False)),
            tiktok_unique_id=str(
                env_map.get("TIKTOK_UNIQUE_ID") or tiktok_cfg.get("unique_id") or ""
            ).strip(),
            tiktok_gift_interrupt_diamonds=int(
                tiktok_cfg.get("gift_interrupt_diamonds", 10)
            ),
            tiktok_ai_disclosure_text=str(
                tiktok_cfg.get("ai_disclosure_text")
                or DEFAULT_TIKTOK_CONFIG["ai_disclosure_text"]
            ),
            motion=motion,
            obs=obs_cfg,
            idle_script=idle_script_cfg,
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


def apply_tiktok_guardrail(text: str) -> tuple[str, bool, list[str]]:
    """Run `sanitize_for_tiktok` safely and log whenever content is modified."""
    original = text or ""
    try:
        result = sanitize_for_tiktok(original)
    except Exception as exc:  # pragma: no cover
        logger.warning("policy_guardrail.sanitize_for_tiktok failed: %s", exc)
        return original, False, []

    sanitized_text = original
    modified = False
    reasons: list[str] = []

    if isinstance(result, str):
        sanitized_text = result
        modified = sanitized_text != original
    elif isinstance(result, tuple) and result:
        sanitized_text = str(result[0])
        if len(result) > 1 and isinstance(result[1], bool):
            modified = result[1]
        else:
            modified = sanitized_text != original
        if len(result) > 2 and isinstance(result[2], (list, tuple)):
            reasons = [str(r) for r in result[2]]
    elif isinstance(result, dict):
        sanitized_text = str(
            result.get("sanitized_text")
            or result.get("text")
            or result.get("speech_text")
            or original
        )
        modified = bool(result.get("modified", sanitized_text != original))
        raw_reasons = result.get("violations") or result.get("reasons") or []
        if isinstance(raw_reasons, (list, tuple)):
            reasons = [str(r) for r in raw_reasons]
    else:
        for attr in ("sanitized_text", "text", "speech_text"):
            val = getattr(result, attr, None)
            if isinstance(val, str):
                sanitized_text = val
                break
        modified = bool(getattr(result, "modified", sanitized_text != original))
        raw_reasons = (
            getattr(result, "violations", None)
            or getattr(result, "reasons", None)
            or []
        )
        if isinstance(raw_reasons, (list, tuple)):
            reasons = [str(r) for r in raw_reasons]

    if modified or sanitized_text != original:
        logger.info(
            "TikTok policy guardrail sanitized speech text (reasons=%s): %r -> %r",
            reasons,
            original,
            sanitized_text,
        )
        modified = True

    return sanitized_text, modified, reasons


def parse_structured_llm_reply(raw_text: str) -> dict[str, str]:
    """Parse Gemini structured JSON output with robust fallback to plain text."""
    text = (raw_text or "").strip()
    parsed: Optional[dict[str, Any]] = None

    if text:
        candidate = _RE_CODE_FENCE.sub("", text).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                parsed = obj
        except ValueError:
            start = candidate.find("{")
            end = candidate.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(candidate[start : end + 1])
                    if isinstance(obj, dict):
                        parsed = obj
                except ValueError:
                    parsed = None

    if parsed is not None:
        speech_text = sanitize_llm_reply(str(parsed.get("speech_text") or ""))
        if speech_text:
            return {
                "speech_text": speech_text,
                "emotion": str(parsed.get("emotion") or "neutral").strip() or "neutral",
                "gesture_id": str(parsed.get("gesture_id") or "idle").strip() or "idle",
                "obs_action": str(parsed.get("obs_action") or "none").strip() or "none",
            }

    return {
        "speech_text": sanitize_llm_reply(text),
        "emotion": "neutral",
        "gesture_id": "idle",
        "obs_action": "none",
    }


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

    def _build_config(self, structured: bool = False) -> Any:
        system_instruction = self.system_prompt
        if structured:
            system_instruction = f"{self.system_prompt}\n\n{STRUCTURED_OUTPUT_INSTRUCTION}"
        if genai_types is not None:
            kwargs: dict[str, Any] = {
                "system_instruction": system_instruction,
                "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens,
            }
            if structured:
                kwargs["response_mime_type"] = "application/json"
            return genai_types.GenerateContentConfig(**kwargs)
        cfg: dict[str, Any] = {  # pragma: no cover
            "system_instruction": system_instruction,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }
        if structured:
            cfg["response_mime_type"] = "application/json"
        return cfg

    async def _call_once(self, prompt: str, structured: bool = False) -> str:
        client = self._get_client()
        gen_config = self._build_config(structured=structured)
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

    async def generate_structured_reply(
        self, viewer_name: str, comment: str
    ) -> dict[str, str]:
        """Generate a structured JSON reply with exponential backoff on 429."""
        safe_viewer = (viewer_name or "Khán giả").strip() or "Khán giả"
        prompt = f"Khán giả {safe_viewer} bình luận: {comment.strip()}"

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                raw_text = await self._call_once(prompt, structured=True)
                return parse_structured_llm_reply(raw_text)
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

    async def generate_reply(self, viewer_name: str, comment: str) -> str:
        """Generate a sanitized Vietnamese reply with exponential backoff on 429."""
        structured = await self.generate_structured_reply(viewer_name, comment)
        return structured["speech_text"]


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
    interrupt: bool = False
    emotion: str = "neutral"
    gesture_id: Optional[str] = None
    obs_action: Optional[str] = None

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
    interrupt: bool = False

    @field_validator("comment")
    @classmethod
    def validate_non_blank_comment(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("comment must not be blank")
        return cleaned


class InterruptRequest(BaseModel):
    sessionid: SessionId


class TikTokConnectRequest(BaseModel):
    unique_id: str

    @field_validator("unique_id")
    @classmethod
    def validate_unique_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("unique_id must not be blank")
        return cleaned


class GestureRequest(BaseModel):
    gesture_id: str
    emotion: str = "neutral"
    sessionid: Optional[SessionId] = None

    @field_validator("gesture_id")
    @classmethod
    def validate_gesture_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("gesture_id must not be blank")
        return cleaned


class MotionToggleRequest(BaseModel):
    enabled: bool


class IdleScriptToggleRequest(BaseModel):
    enabled: bool


class ScriptRunRequest(BaseModel):
    script_id: str
    sessionid: Optional[SessionId] = None
    loop: Optional[bool] = None

    @field_validator("script_id")
    @classmethod
    def validate_script_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("script_id must not be blank")
        return cleaned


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
    emotion: str = "neutral",
    livetalking_url: str = "",
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {
        "sessionid": sessionid,
        "text": text,
        "interrupt": interrupt,
        "emotion": (emotion or "neutral").strip() or "neutral",
    }
    cleaned_lt_url = _normalize_url(livetalking_url)
    if cleaned_lt_url:
        payload["livetalking_url"] = cleaned_lt_url
    try:
        resp = await client.post(
            f"{tts_base_url}/speak_vn",
            json=payload,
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
    if (
        cleaned_lt_url
        and isinstance(data, dict)
        and data.get("livetalking_forwarded") is False
    ):
        logger.warning(
            "TTS /speak_vn failed to forward audio to LiveTalking (%s): status=%s detail=%s",
            cleaned_lt_url,
            data.get("livetalking_status"),
            data.get("livetalking_detail"),
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return data, latency_ms


async def _trigger_livetalking_gesture(
    client: httpx.AsyncClient,
    livetalking_base_url: str,
    gesture_id: str,
    gesture_map: Mapping[str, int],
    sessionid: Optional[SessionId] = None,
    audiotype_override: Optional[int] = None,
    reinit: bool = True,
) -> dict[str, Any]:
    """Best-effort non-blocking trigger for LiveTalking audiotype / gesture switch."""
    audiotype = audiotype_override if audiotype_override is not None else gesture_map.get(gesture_id)
    if audiotype is None:
        return {
            "triggered": False,
            "gesture_id": gesture_id,
            "audiotype": None,
            "reason": f"Unknown gesture_id '{gesture_id}'",
        }
    if not livetalking_base_url:
        return {
            "triggered": False,
            "gesture_id": gesture_id,
            "audiotype": audiotype,
            "reason": "COLAB_LIVETALKING_URL not configured",
        }

    payload: dict[str, Any] = {"audiotype": audiotype, "reinit": bool(reinit)}
    if sessionid is not None:
        payload["sessionid"] = sessionid

    try:
        resp = await client.post(
            f"{livetalking_base_url}/set_audiotype",
            json=payload,
            timeout=2.5,
        )
        ok = 200 <= resp.status_code < 300
        if not ok:
            logger.debug(
                "LiveTalking /set_audiotype returned HTTP %d for gesture=%s (audiotype=%s)",
                resp.status_code,
                gesture_id,
                audiotype,
            )
        return {
            "triggered": ok,
            "gesture_id": gesture_id,
            "audiotype": audiotype,
            "status_code": resp.status_code,
        }
    except Exception as exc:
        logger.debug(
            "Best-effort LiveTalking gesture trigger skipped (gesture=%s, audiotype=%s): %s",
            gesture_id,
            audiotype,
            exc,
        )
        return {
            "triggered": False,
            "gesture_id": gesture_id,
            "audiotype": audiotype,
            "reason": str(exc),
        }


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

    motion_controller = (
        AntiLoopMotionController(cfg.motion)
        if AntiLoopMotionController is not None
        else None
    )
    obs_bridge = OBSBridge(cfg.obs) if OBSBridge is not None else None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if owns_http_client:
            application.state.http_client = httpx.AsyncClient(follow_redirects=True)
        else:
            application.state.http_client = http_client
        application.state.speech_lock = asyncio.Lock()

        async def _idle_motion_loop() -> None:
            while True:
                mc = getattr(application.state, "motion_controller", None)
                hold_sec = float(cfg.motion.get("idle_switch_min_sec", 7.0))
                if mc is not None and getattr(mc, "enabled", False):
                    if not getattr(application.state, "is_speaking", False):
                        try:
                            action = mc.next_idle_action()
                            hold_sec = float(action.get("hold_sec", hold_sec))
                            rt_local = application.state.runtime_config
                            client_local = getattr(application.state, "http_client", None)
                            sessionid = getattr(application.state, "last_sessionid", None)
                            if (
                                sessionid is not None
                                and client_local is not None
                                and rt_local.colab_livetalking_url
                            ):
                                asyncio.create_task(
                                    _trigger_livetalking_gesture(
                                        client=client_local,
                                        livetalking_base_url=rt_local.colab_livetalking_url,
                                        gesture_id="idle",
                                        gesture_map=rt_local.gestures,
                                        sessionid=sessionid,
                                        audiotype_override=action.get("audiotype"),
                                        reinit=False,
                                    )
                                )
                        except Exception as exc:  # pragma: no cover
                            logger.debug("Idle motion loop iteration skipped: %s", exc)
                await asyncio.sleep(max(1.0, hold_sec))

        async def _idle_sales_script_loop() -> None:
            while True:
                interval = float(
                    getattr(application.state, "idle_script_interval_sec", 20.0)
                )
                await asyncio.sleep(max(1.0, interval))
                if not getattr(application.state, "idle_script_enabled", False):
                    continue
                if getattr(application.state, "is_speaking", False):
                    continue
                lines = getattr(application.state, "idle_script_lines", []) or []
                rt_local = application.state.runtime_config
                sessionid = getattr(application.state, "last_sessionid", None)
                client_local = getattr(application.state, "http_client", None)
                if (
                    not lines
                    or not rt_local.colab_tts_url
                    or sessionid is None
                    or client_local is None
                ):
                    continue

                idx = int(getattr(application.state, "idle_script_index", 0)) % len(lines)
                raw_line = str(lines[idx])
                application.state.idle_script_index = (idx + 1) % len(lines)
                safe_line, _, _ = apply_tiktok_guardrail(raw_line)
                if not safe_line:
                    continue

                speech_lock = getattr(application.state, "speech_lock", None) or asyncio.Lock()
                async with speech_lock:
                    application.state.is_speaking = True
                    try:
                        await _call_speak_vn(
                            client=client_local,
                            tts_base_url=rt_local.colab_tts_url,
                            sessionid=sessionid,
                            text=safe_line,
                            interrupt=False,
                            livetalking_url=rt_local.colab_livetalking_url,
                        )
                        application.state.idle_script_spoken_count = (
                            getattr(application.state, "idle_script_spoken_count", 0) + 1
                        )
                        application.state.idle_script_last_line = safe_line
                    except Exception as exc:  # pragma: no cover
                        logger.debug("P3 idle sales script speak skipped: %s", exc)
                    finally:
                        application.state.is_speaking = False

        idle_task = asyncio.create_task(_idle_motion_loop())
        idle_script_task = asyncio.create_task(_idle_sales_script_loop())
        application.state.idle_motion_task = idle_task
        application.state.idle_script_task = idle_script_task

        try:
            yield
        finally:
            script_task = getattr(application.state, "script_runner_task", None)
            bg_tasks = [idle_task, idle_script_task]
            if script_task is not None:
                bg_tasks.append(script_task)
            for bg_task in bg_tasks:
                bg_task.cancel()
                try:
                    await bg_task
                except asyncio.CancelledError:
                    pass
            ob = getattr(application.state, "obs_bridge", None)
            if ob is not None:
                try:
                    ob.disconnect()
                except Exception as exc:  # pragma: no cover
                    logger.debug("Error disconnecting OBS bridge on shutdown: %s", exc)
            bridge = getattr(application.state, "tiktok_bridge", None)
            if bridge is not None:
                try:
                    disconnect_fn = getattr(bridge, "disconnect", None) or getattr(
                        bridge, "stop", None
                    )
                    if disconnect_fn is not None:
                        res = disconnect_fn()
                        if inspect.isawaitable(res):
                            await res
                except Exception as exc:  # pragma: no cover
                    logger.warning("Error disconnecting TikTok bridge on shutdown: %s", exc)
                application.state.tiktok_bridge = None
                application.state.tiktok_connected = False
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
    application.state.tiktok_bridge = None
    application.state.tiktok_connected = False
    application.state.tiktok_unique_id = cfg.tiktok_unique_id
    application.state.tiktok_events_received = 0
    application.state.last_sessionid = None
    application.state.is_speaking = False
    application.state.motion_controller = motion_controller
    application.state.obs_bridge = obs_bridge
    application.state.idle_script_enabled = bool(cfg.idle_script.get("enabled", False))
    application.state.idle_script_interval_sec = float(
        cfg.idle_script.get("interval_sec", 20.0)
    )
    application.state.idle_script_lines = list(
        cfg.idle_script.get("lines") or DEFAULT_IDLE_SCRIPT_CONFIG["lines"]
    )
    application.state.idle_script_index = 0
    application.state.idle_script_spoken_count = 0
    application.state.idle_script_last_line = ""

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
            "gestures": copy.deepcopy(rt.gestures),
            "tiktok": {
                "enabled": rt.tiktok_enabled,
                "unique_id": rt.tiktok_unique_id,
                "gift_interrupt_diamonds": rt.tiktok_gift_interrupt_diamonds,
                "ai_disclosure_text": rt.tiktok_ai_disclosure_text,
            },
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

        request.app.state.last_sessionid = data["sessionid"]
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
        request.app.state.last_sessionid = payload.sessionid
        safe_text, policy_sanitized, _ = apply_tiktok_guardrail(payload.text)
        client = _get_http_client(request)

        emotion = (payload.emotion or "neutral").strip() or "neutral"
        gesture_id = (payload.gesture_id or "").strip() or None
        obs_action = (payload.obs_action or "").strip() or None

        if gesture_id:
            mc = getattr(request.app.state, "motion_controller", None)
            resolved_audiotype: Optional[int] = None
            if mc is not None:
                try:
                    resolved = mc.resolve_gesture(gesture_id, emotion)
                    resolved_audiotype = resolved.get("audiotype")
                except Exception as exc:  # pragma: no cover
                    logger.debug("motion_controller.resolve_gesture failed: %s", exc)
            if rt.colab_livetalking_url:
                asyncio.create_task(
                    _trigger_livetalking_gesture(
                        client=client,
                        livetalking_base_url=rt.colab_livetalking_url,
                        gesture_id=gesture_id,
                        gesture_map=rt.gestures,
                        sessionid=payload.sessionid,
                        audiotype_override=resolved_audiotype,
                    )
                )

        obs_result: Optional[dict[str, Any]] = None
        ob = getattr(request.app.state, "obs_bridge", None)
        if ob is not None and obs_action and obs_action != "none":
            try:
                obs_result = ob.handle_action(obs_action)
            except Exception as exc:  # pragma: no cover
                logger.debug("obs_bridge.handle_action failed: %s", exc)

        speech_lock = getattr(request.app.state, "speech_lock", None)
        if speech_lock is None:
            speech_lock = asyncio.Lock()
            request.app.state.speech_lock = speech_lock

        if payload.interrupt:
            request.app.state.is_speaking = True
            try:
                tts_response, latency_ms = await _call_speak_vn(
                    client=client,
                    tts_base_url=rt.colab_tts_url,
                    sessionid=payload.sessionid,
                    text=safe_text,
                    interrupt=True,
                    emotion=emotion,
                    livetalking_url=rt.colab_livetalking_url,
                )
            finally:
                request.app.state.is_speaking = False
        else:
            async with speech_lock:
                request.app.state.is_speaking = True
                try:
                    tts_response, latency_ms = await _call_speak_vn(
                        client=client,
                        tts_base_url=rt.colab_tts_url,
                        sessionid=payload.sessionid,
                        text=safe_text,
                        interrupt=False,
                        emotion=emotion,
                        livetalking_url=rt.colab_livetalking_url,
                    )
                finally:
                    request.app.state.is_speaking = False
        lt_forwarded = (
            tts_response.get("livetalking_forwarded")
            if isinstance(tts_response, dict)
            else None
        )
        lt_detail = (
            tts_response.get("livetalking_detail")
            if isinstance(tts_response, dict)
            else None
        )
        speak_ok = not (bool(rt.colab_livetalking_url) and lt_forwarded is False)
        return {
            "ok": speak_ok,
            "latency_ms": latency_ms,
            "livetalking_forwarded": lt_forwarded,
            "livetalking_detail": lt_detail,
            "tts_response": tts_response,
            "policy_sanitized": policy_sanitized,
            "emotion": emotion,
            "gesture_id": gesture_id,
            "obs_action": obs_action,
            "obs_result": obs_result,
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

        request.app.state.last_sessionid = payload.sessionid
        total_t0 = time.perf_counter()
        llm_t0 = time.perf_counter()
        try:
            if hasattr(llm, "generate_structured_reply"):
                structured = await llm.generate_structured_reply(
                    payload.viewer_name, payload.comment
                )
            else:
                raw_reply = await llm.generate_reply(payload.viewer_name, payload.comment)
                structured = parse_structured_llm_reply(raw_reply)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini LLM error: {exc}",
            ) from exc

        speech_text = sanitize_llm_reply(str(structured.get("speech_text") or ""))
        emotion = str(structured.get("emotion") or "neutral")
        gesture_id = str(structured.get("gesture_id") or "idle")
        obs_action = str(structured.get("obs_action") or "none")
        llm_ms = round((time.perf_counter() - llm_t0) * 1000.0, 2)

        if not speech_text:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty reply",
            )

        reply_text, policy_sanitized, _ = apply_tiktok_guardrail(speech_text)

        client = _get_http_client(request)
        mc = getattr(request.app.state, "motion_controller", None)
        resolved_audiotype: Optional[int] = None
        if mc is not None and gesture_id:
            try:
                resolved = mc.resolve_gesture(gesture_id, emotion)
                resolved_audiotype = resolved.get("audiotype")
            except Exception as exc:  # pragma: no cover
                logger.debug("motion_controller.resolve_gesture failed: %s", exc)

        if gesture_id and gesture_id != "idle" and rt.colab_livetalking_url:
            asyncio.create_task(
                _trigger_livetalking_gesture(
                    client=client,
                    livetalking_base_url=rt.colab_livetalking_url,
                    gesture_id=gesture_id,
                    gesture_map=rt.gestures,
                    sessionid=payload.sessionid,
                    audiotype_override=resolved_audiotype,
                )
            )

        obs_result: Optional[dict[str, Any]] = None
        ob = getattr(request.app.state, "obs_bridge", None)
        if ob is not None and obs_action and obs_action != "none":
            try:
                obs_result = ob.handle_action(obs_action)
            except Exception as exc:  # pragma: no cover
                logger.debug("obs_bridge.handle_action failed: %s", exc)

        speech_lock = getattr(request.app.state, "speech_lock", None)
        if speech_lock is None:
            speech_lock = asyncio.Lock()
            request.app.state.speech_lock = speech_lock

        if payload.interrupt:
            request.app.state.is_speaking = True
            try:
                tts_response, tts_ms = await _call_speak_vn(
                    client=client,
                    tts_base_url=rt.colab_tts_url,
                    sessionid=payload.sessionid,
                    text=reply_text,
                    interrupt=True,
                    emotion=emotion,
                    livetalking_url=rt.colab_livetalking_url,
                )
            finally:
                request.app.state.is_speaking = False
        else:
            async with speech_lock:
                request.app.state.is_speaking = True
                try:
                    tts_response, tts_ms = await _call_speak_vn(
                        client=client,
                        tts_base_url=rt.colab_tts_url,
                        sessionid=payload.sessionid,
                        text=reply_text,
                        interrupt=False,
                        emotion=emotion,
                        livetalking_url=rt.colab_livetalking_url,
                    )
                finally:
                    request.app.state.is_speaking = False
        total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)
        lt_forwarded = (
            tts_response.get("livetalking_forwarded")
            if isinstance(tts_response, dict)
            else None
        )
        lt_detail = (
            tts_response.get("livetalking_detail")
            if isinstance(tts_response, dict)
            else None
        )
        comment_ok = not (bool(rt.colab_livetalking_url) and lt_forwarded is False)

        return {
            "ok": comment_ok,
            "viewer_name": payload.viewer_name,
            "comment": payload.comment,
            "reply_text": reply_text,
            "emotion": emotion,
            "gesture_id": gesture_id,
            "obs_action": obs_action,
            "obs_result": obs_result,
            "policy_sanitized": policy_sanitized,
            "llm_ms": llm_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
            "livetalking_forwarded": lt_forwarded,
            "livetalking_detail": lt_detail,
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

    @application.post("/api/gesture")
    async def trigger_gesture(
        payload: GestureRequest, request: Request
    ) -> dict[str, Any]:
        rt = _get_runtime(request)
        if payload.gesture_id not in rt.gestures:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown gesture_id '{payload.gesture_id}'. Available: {sorted(rt.gestures.keys())}",
            )
        client = _get_http_client(request)
        sessionid = (
            payload.sessionid
            if payload.sessionid is not None
            else getattr(request.app.state, "last_sessionid", None)
        )
        mc = getattr(request.app.state, "motion_controller", None)
        resolved_motion: Optional[dict[str, Any]] = None
        resolved_audiotype: Optional[int] = None
        if mc is not None:
            try:
                resolved_motion = mc.resolve_gesture(payload.gesture_id, payload.emotion)
                resolved_audiotype = resolved_motion.get("audiotype")
            except Exception as exc:  # pragma: no cover
                logger.debug("motion_controller.resolve_gesture failed: %s", exc)

        result = await _trigger_livetalking_gesture(
            client=client,
            livetalking_base_url=rt.colab_livetalking_url,
            gesture_id=payload.gesture_id,
            gesture_map=rt.gestures,
            sessionid=sessionid,
            audiotype_override=resolved_audiotype,
        )
        response: dict[str, Any] = {
            "ok": True,
            **result,
        }
        if resolved_motion is not None:
            response["motion"] = resolved_motion
        return response

    @application.get("/api/motion/status")
    async def motion_status(request: Request) -> dict[str, Any]:
        mc = getattr(request.app.state, "motion_controller", None)
        if mc is None:
            return {
                "available": False,
                "enabled": False,
                "is_speaking": bool(getattr(request.app.state, "is_speaking", False)),
            }
        return {
            "available": True,
            "is_speaking": bool(getattr(request.app.state, "is_speaking", False)),
            **mc.status(),
        }

    @application.post("/api/motion/toggle")
    async def motion_toggle(
        payload: MotionToggleRequest, request: Request
    ) -> dict[str, Any]:
        mc = getattr(request.app.state, "motion_controller", None)
        if mc is None:
            raise HTTPException(
                status_code=503,
                detail="AntiLoopMotionController module is not available",
            )
        mc.enabled = bool(payload.enabled)
        return {
            "ok": True,
            "enabled": mc.enabled,
            **mc.status(),
        }

    @application.get("/api/obs/status")
    async def obs_status(request: Request) -> dict[str, Any]:
        ob = getattr(request.app.state, "obs_bridge", None)
        if ob is None:
            return {
                "available": False,
                "enabled": False,
                "connected": False,
            }
        return {
            "available": True,
            **ob.status(),
        }

    @application.get("/api/idle-script/status")
    async def idle_script_status(request: Request) -> dict[str, Any]:
        lines = getattr(request.app.state, "idle_script_lines", []) or []
        return {
            "enabled": bool(getattr(request.app.state, "idle_script_enabled", False)),
            "interval_sec": float(
                getattr(request.app.state, "idle_script_interval_sec", 20.0)
            ),
            "lines_count": len(lines),
            "next_index": int(getattr(request.app.state, "idle_script_index", 0)),
            "spoken_count": int(
                getattr(request.app.state, "idle_script_spoken_count", 0)
            ),
            "last_line": str(getattr(request.app.state, "idle_script_last_line", "")),
        }

    @application.post("/api/idle-script/toggle")
    async def idle_script_toggle(
        payload: IdleScriptToggleRequest, request: Request
    ) -> dict[str, Any]:
        request.app.state.idle_script_enabled = bool(payload.enabled)
        return {
            "ok": True,
            "enabled": request.app.state.idle_script_enabled,
            "interval_sec": float(
                getattr(request.app.state, "idle_script_interval_sec", 20.0)
            ),
            "lines_count": len(
                getattr(request.app.state, "idle_script_lines", []) or []
            ),
        }

    @application.post("/api/tiktok/connect")
    async def tiktok_connect(
        payload: TikTokConnectRequest, request: Request
    ) -> dict[str, Any]:
        rt = _get_runtime(request)
        if TikTokLiveBridge is None:
            raise HTTPException(
                status_code=503,
                detail="TikTokLiveBridge module is not available",
            )

        existing = getattr(request.app.state, "tiktok_bridge", None)
        if existing is not None:
            try:
                stop_fn = getattr(existing, "disconnect", None) or getattr(
                    existing, "stop", None
                )
                if stop_fn is not None:
                    res = stop_fn()
                    if inspect.isawaitable(res):
                        await res
            except Exception as exc:
                logger.warning("Failed to disconnect previous TikTok bridge: %s", exc)
            request.app.state.tiktok_bridge = None
            request.app.state.tiktok_connected = False

        async def _on_tiktok_event(event: Any) -> None:
            request.app.state.tiktok_events_received = (
                getattr(request.app.state, "tiktok_events_received", 0) + 1
            )
            logger.info("Received TikTok live event: %s", event)

        try:
            init_sig = inspect.signature(TikTokLiveBridge.__init__)
            params = init_sig.parameters
            kwargs: dict[str, Any] = {}
            if "unique_id" in params:
                kwargs["unique_id"] = payload.unique_id
            if "on_event" in params:
                kwargs["on_event"] = _on_tiktok_event
            elif "callback" in params:
                kwargs["callback"] = _on_tiktok_event
            if "gift_interrupt_diamonds" in params:
                kwargs["gift_interrupt_diamonds"] = rt.tiktok_gift_interrupt_diamonds

            bridge = TikTokLiveBridge(**kwargs) if kwargs else TikTokLiveBridge(payload.unique_id)
            start_fn = getattr(bridge, "connect", None) or getattr(bridge, "start", None)
            if start_fn is not None:
                res = start_fn()
                if inspect.isawaitable(res):
                    await res
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to connect TikTok Live for {payload.unique_id}: {exc}",
            ) from exc

        rt.tiktok_unique_id = payload.unique_id
        rt.tiktok_enabled = True
        request.app.state.tiktok_bridge = bridge
        request.app.state.tiktok_unique_id = payload.unique_id
        request.app.state.tiktok_connected = True
        return {
            "ok": True,
            "connected": True,
            "unique_id": payload.unique_id,
            "ai_disclosure_text": rt.tiktok_ai_disclosure_text,
        }

    @application.post("/api/tiktok/disconnect")
    async def tiktok_disconnect(request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        bridge = getattr(request.app.state, "tiktok_bridge", None)
        if bridge is not None:
            try:
                stop_fn = getattr(bridge, "disconnect", None) or getattr(
                    bridge, "stop", None
                )
                if stop_fn is not None:
                    res = stop_fn()
                    if inspect.isawaitable(res):
                        await res
            except Exception as exc:
                logger.warning("Error disconnecting TikTok bridge: %s", exc)
        request.app.state.tiktok_bridge = None
        request.app.state.tiktok_connected = False
        rt.tiktok_enabled = False
        return {
            "ok": True,
            "connected": False,
            "unique_id": getattr(request.app.state, "tiktok_unique_id", ""),
        }

    @application.get("/api/tiktok/status")
    async def tiktok_status(request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        bridge = getattr(request.app.state, "tiktok_bridge", None)
        connected = bool(getattr(request.app.state, "tiktok_connected", False))
        if bridge is not None:
            if hasattr(bridge, "is_connected"):
                val = bridge.is_connected
                connected = bool(val() if callable(val) else val)
            elif hasattr(bridge, "connected"):
                connected = bool(bridge.connected)
        return {
            "available": TikTokLiveBridge is not None,
            "enabled": rt.tiktok_enabled,
            "connected": connected,
            "unique_id": getattr(request.app.state, "tiktok_unique_id", rt.tiktok_unique_id),
            "gift_interrupt_diamonds": rt.tiktok_gift_interrupt_diamonds,
            "ai_disclosure_text": rt.tiktok_ai_disclosure_text,
            "events_received": getattr(request.app.state, "tiktok_events_received", 0),
        }

    scripts_dir = Path(__file__).resolve().parent.parent / "data" / "scripts"
    application.state.script_runner_task = None
    application.state.script_runner_state = {
        "running": False,
        "script_id": None,
        "current_cue_id": None,
        "current_stage": None,
        "cue_index": 0,
        "total_cues": 0,
    }

    def _load_script_files() -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        if not scripts_dir.exists():
            return results
        for fp in sorted(scripts_dir.glob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("cues"), list):
                    data.setdefault("script_id", fp.stem)
                    data.setdefault("title", fp.stem)
                    results.append(data)
            except Exception as exc:
                logger.warning("Skipping invalid script JSON %s: %s", fp.name, exc)
        return results

    @application.get("/api/scripts")
    async def list_scripts(request: Request) -> dict[str, Any]:
        scripts = _load_script_files()
        return {
            "ok": True,
            "scripts": [
                {
                    "script_id": s.get("script_id"),
                    "title": s.get("title"),
                    "description": s.get("description", ""),
                    "loop": bool(s.get("loop", False)),
                    "cue_count": len(s.get("cues") or []),
                }
                for s in scripts
            ],
            "runner": getattr(request.app.state, "script_runner_state", {}),
        }

    @application.post("/api/scripts/run")
    async def run_script(payload: ScriptRunRequest, request: Request) -> dict[str, Any]:
        rt = _get_runtime(request)
        if not rt.colab_tts_url:
            raise HTTPException(
                status_code=400,
                detail="COLAB_TTS_URL is not configured",
            )
        sessionid = (
            payload.sessionid
            if payload.sessionid is not None
            else getattr(request.app.state, "last_sessionid", None)
        )
        if sessionid is None:
            raise HTTPException(
                status_code=400,
                detail="No active WebRTC sessionid. Connect Avatar first.",
            )

        scripts = {str(s.get("script_id")): s for s in _load_script_files()}
        script = scripts.get(payload.script_id)
        if script is None:
            raise HTTPException(
                status_code=404,
                detail=f"Script '{payload.script_id}' not found in data/scripts/",
            )
        cues = script.get("cues") or []
        if not cues:
            raise HTTPException(status_code=400, detail="Script has no cues")

        prev_task = getattr(request.app.state, "script_runner_task", None)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()
            try:
                await prev_task
            except asyncio.CancelledError:
                pass

        should_loop = (
            bool(payload.loop)
            if payload.loop is not None
            else bool(script.get("loop", False))
        )
        default_pause = float(script.get("default_pause_sec", 4.0))
        app_ref = request.app

        async def _cue_runner() -> None:
            app_ref.state.script_runner_state = {
                "running": True,
                "script_id": payload.script_id,
                "current_cue_id": None,
                "current_stage": None,
                "cue_index": 0,
                "total_cues": len(cues),
            }
            try:
                while True:
                    for idx, cue in enumerate(cues):
                        speech_raw = str(cue.get("speech_text") or "").strip()
                        if not speech_raw:
                            continue
                        safe_text, _, _ = apply_tiktok_guardrail(speech_raw)
                        if not safe_text:
                            continue
                        emotion = str(cue.get("emotion") or "neutral").strip() or "neutral"
                        gesture_id = str(cue.get("gesture_id") or "idle").strip() or "idle"
                        obs_action = str(cue.get("obs_action") or "none").strip() or "none"
                        pause_sec = float(cue.get("pause_after_sec", default_pause))
                        interruptible = bool(cue.get("interruptible", True))

                        app_ref.state.script_runner_state.update(
                            {
                                "current_cue_id": cue.get("id", f"cue_{idx + 1}"),
                                "current_stage": cue.get("stage", ""),
                                "cue_index": idx + 1,
                            }
                        )

                        # Yield politely if a live comment is currently being spoken
                        while interruptible and getattr(app_ref.state, "is_speaking", False):
                            await asyncio.sleep(0.5)

                        rt_local = app_ref.state.runtime_config
                        client_local = getattr(app_ref.state, "http_client", None)
                        if client_local is None or not rt_local.colab_tts_url:
                            return

                        mc = getattr(app_ref.state, "motion_controller", None)
                        resolved_audiotype: Optional[int] = None
                        if mc is not None and gesture_id:
                            try:
                                resolved = mc.resolve_gesture(gesture_id, emotion)
                                resolved_audiotype = resolved.get("audiotype")
                            except Exception as exc:  # pragma: no cover
                                logger.debug("Script cue resolve_gesture failed: %s", exc)

                        if gesture_id and rt_local.colab_livetalking_url:
                            asyncio.create_task(
                                _trigger_livetalking_gesture(
                                    client=client_local,
                                    livetalking_base_url=rt_local.colab_livetalking_url,
                                    gesture_id=gesture_id,
                                    gesture_map=rt_local.gestures,
                                    sessionid=sessionid,
                                    audiotype_override=resolved_audiotype,
                                    reinit=(gesture_id != "idle"),
                                )
                            )

                        ob = getattr(app_ref.state, "obs_bridge", None)
                        if ob is not None and obs_action and obs_action != "none":
                            try:
                                ob.handle_action(obs_action)
                            except Exception as exc:  # pragma: no cover
                                logger.debug("Script cue obs_action failed: %s", exc)

                        speech_lock = getattr(app_ref.state, "speech_lock", None) or asyncio.Lock()
                        should_interrupt = not interruptible
                        if should_interrupt:
                            app_ref.state.is_speaking = True
                            try:
                                await _call_speak_vn(
                                    client=client_local,
                                    tts_base_url=rt_local.colab_tts_url,
                                    sessionid=sessionid,
                                    text=safe_text,
                                    interrupt=True,
                                    emotion=emotion,
                                    livetalking_url=rt_local.colab_livetalking_url,
                                )
                            except Exception as exc:  # pragma: no cover
                                logger.warning("Script cue %s failed: %s", cue.get("id"), exc)
                            finally:
                                app_ref.state.is_speaking = False
                        else:
                            async with speech_lock:
                                app_ref.state.is_speaking = True
                                try:
                                    await _call_speak_vn(
                                        client=client_local,
                                        tts_base_url=rt_local.colab_tts_url,
                                        sessionid=sessionid,
                                        text=safe_text,
                                        interrupt=False,
                                        emotion=emotion,
                                        livetalking_url=rt_local.colab_livetalking_url,
                                    )
                                except Exception as exc:  # pragma: no cover
                                    logger.warning("Script cue %s failed: %s", cue.get("id"), exc)
                                finally:
                                    app_ref.state.is_speaking = False

                        await asyncio.sleep(max(0.5, pause_sec))
                    if not should_loop:
                        break
            except asyncio.CancelledError:
                raise
            finally:
                app_ref.state.script_runner_state["running"] = False

        task = asyncio.create_task(_cue_runner())
        request.app.state.script_runner_task = task
        return {
            "ok": True,
            "running": True,
            "script_id": payload.script_id,
            "total_cues": len(cues),
            "loop": should_loop,
        }

    @application.post("/api/scripts/stop")
    async def stop_script(request: Request) -> dict[str, Any]:
        task = getattr(request.app.state, "script_runner_task", None)
        stopped = False
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            stopped = True
        request.app.state.script_runner_task = None
        state = getattr(request.app.state, "script_runner_state", {})
        state["running"] = False
        return {"ok": True, "stopped": stopped, "runner": state}

    return application


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    host = os.getenv("LOCAL_HOST", "127.0.0.1")
    port = int(os.getenv("LOCAL_PORT", "8080"))
    uvicorn.run("orchestrator.llm_responder:app", host=host, port=port, reload=False)
