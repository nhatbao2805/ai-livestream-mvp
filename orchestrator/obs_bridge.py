"""OBS WebSocket v5 Bridge for AI Livestream MVP.

Provides graceful fallback when `obsws-python` is not installed or OBS Studio
is not running. Handles structured `obs_action` commands emitted by the LLM
(`show_product_card`, `hide_product_card`, `show_promo_banner`, `none`).
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

try:
    import obsws_python as obsws  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    obsws = None  # type: ignore[assignment]

logger = logging.getLogger("orchestrator.obs_bridge")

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

SUPPORTED_OBS_ACTIONS = {
    "show_product_card",
    "hide_product_card",
    "show_promo_banner",
    "none",
}


class OBSBridge:
    """Best-effort OBS WebSocket controller with graceful offline fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        client: Any = None,
    ) -> None:
        cfg = dict(DEFAULT_OBS_CONFIG)
        if isinstance(config, Mapping):
            cfg.update(config)
        sources = dict(DEFAULT_OBS_CONFIG["sources"])
        if isinstance(cfg.get("sources"), Mapping):
            sources.update(cfg["sources"])

        self.enabled: bool = bool(cfg.get("enabled", False))
        self.host: str = str(cfg.get("host", "127.0.0.1"))
        self.port: int = int(cfg.get("port", 4455))
        self.password: str = str(cfg.get("password", ""))
        self.scene_name: str = str(cfg.get("scene_name", "MainLive"))
        self.sources: dict[str, str] = {str(k): str(v) for k, v in sources.items()}

        self._client: Any = client
        self._connected: bool = client is not None
        self._last_action: str = "none"
        self._last_error: Optional[str] = None
        self._actions_executed: int = 0

    @property
    def obsws_installed(self) -> bool:
        return obsws is not None

    @property
    def connected(self) -> bool:
        return self._connected and self._client is not None

    def connect(self) -> bool:
        """Attempt to connect to OBS WebSocket v5; never raises on failure."""
        if self._client is not None:
            self._connected = True
            return True
        if not self.enabled:
            self._last_error = "OBS bridge is disabled in config"
            self._connected = False
            return False
        if obsws is None:
            self._last_error = "obsws-python is not installed"
            self._connected = False
            return False
        try:
            self._client = obsws.ReqClient(
                host=self.host,
                port=self.port,
                password=self.password,
                timeout=3,
            )
            self._connected = True
            self._last_error = None
            return True
        except Exception as exc:  # pragma: no cover
            self._client = None
            self._connected = False
            self._last_error = str(exc)
            logger.debug("OBS WebSocket connection failed (%s:%s): %s", self.host, self.port, exc)
            return False

    def disconnect(self) -> None:
        """Close OBS WebSocket connection cleanly if open."""
        if self._client is not None:
            try:
                close_fn = getattr(self._client, "disconnect", None) or getattr(
                    self._client, "close", None
                )
                if callable(close_fn):
                    close_fn()
            except Exception as exc:  # pragma: no cover
                logger.debug("OBS WebSocket disconnect error: %s", exc)
        self._client = None
        self._connected = False

    def _set_source_visible(self, source_name: str, visible: bool) -> dict[str, Any]:
        if not self.connected:
            self.connect()
        if not self.connected or self._client is None:
            return {
                "executed": False,
                "source": source_name,
                "visible": visible,
                "reason": self._last_error or "OBS WebSocket not connected",
            }
        try:
            item_resp = self._client.get_scene_item_id(self.scene_name, source_name)
            scene_item_id = getattr(item_resp, "scene_item_id", item_resp)
            self._client.set_scene_item_enabled(self.scene_name, scene_item_id, visible)
            self._actions_executed += 1
            self._last_error = None
            return {
                "executed": True,
                "scene": self.scene_name,
                "source": source_name,
                "visible": visible,
            }
        except Exception as exc:
            self._last_error = str(exc)
            logger.debug("OBS action failed on %s/%s: %s", self.scene_name, source_name, exc)
            return {
                "executed": False,
                "scene": self.scene_name,
                "source": source_name,
                "visible": visible,
                "reason": str(exc),
            }

    def handle_action(self, obs_action: str) -> dict[str, Any]:
        """Dispatch an LLM `obs_action` string safely."""
        action = (obs_action or "none").strip() or "none"
        self._last_action = action

        if action == "none":
            return {"ok": True, "action": "none", "executed": False, "reason": "no-op"}

        if action == "show_product_card":
            res = self._set_source_visible(
                self.sources.get("product_card", "ProductCardOverlay"), True
            )
            return {"ok": True, "action": action, **res}

        if action == "hide_product_card":
            res = self._set_source_visible(
                self.sources.get("product_card", "ProductCardOverlay"), False
            )
            return {"ok": True, "action": action, **res}

        if action == "show_promo_banner":
            res = self._set_source_visible(
                self.sources.get("promo_banner", "PromoBannerOverlay"), True
            )
            return {"ok": True, "action": action, **res}

        return {
            "ok": True,
            "action": action,
            "executed": False,
            "reason": f"Unsupported obs_action '{action}'",
        }

    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "connected": self.connected,
            "obsws_installed": self.obsws_installed,
            "host": self.host,
            "port": self.port,
            "scene_name": self.scene_name,
            "last_action": self._last_action,
            "actions_executed": self._actions_executed,
            "last_error": self._last_error,
        }
