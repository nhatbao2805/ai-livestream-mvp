"""Anti-Loop Motion Controller for natural, non-repetitive avatar idle & gesture playback."""

from __future__ import annotations

import random
from typing import Any

DEFAULT_IDLE_POOL: list[int] = [1, 11, 12]
DEFAULT_GESTURE_POOLS: dict[str, list[int]] = {
    "idle": [1, 11, 12],
    "greet": [2],
    "excited": [3],
    "point_product": [4],
    "hold_product": [5],
}


class AntiLoopMotionController:
    """Selects non-repeating idle/gesture clips with subtle speed jitter and transitions."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.enabled: bool = bool(
            cfg.get("anti_loop_enabled", cfg.get("enabled", True))
        )
        raw_idle = cfg.get("idle_pool") or DEFAULT_IDLE_POOL
        self.idle_pool: list[int] = [int(x) for x in raw_idle] or list(DEFAULT_IDLE_POOL)

        raw_gestures = cfg.get("gesture_pools") or DEFAULT_GESTURE_POOLS
        self.gesture_pools: dict[str, list[int]] = {
            str(k): ([int(x) for x in v] if isinstance(v, (list, tuple)) else [int(v)])
            for k, v in raw_gestures.items()
        }

        mode = str(cfg.get("transition_mode", "crossfade")).lower()
        self.transition_mode: str = mode if mode in ("crossfade", "rife") else "crossfade"
        self.transition_frames: int = max(0, int(cfg.get("transition_frames", 5)))
        self.idle_switch_min_sec: float = float(cfg.get("idle_switch_min_sec", 7.0))
        self.idle_switch_max_sec: float = max(
            self.idle_switch_min_sec, float(cfg.get("idle_switch_max_sec", 14.0))
        )
        self.micro_speed_jitter: float = max(0.0, float(cfg.get("micro_speed_jitter", 0.04)))

        self.last_audiotype: int | None = None
        self._last_idle_audiotype: int | None = None
        self.last_gesture: str = "idle"
        self.idle_switches: int = 0

    def _random_speed_factor(self) -> float:
        if self.micro_speed_jitter <= 0.0:
            return 1.0
        return round(
            random.uniform(1.0 - self.micro_speed_jitter, 1.0 + self.micro_speed_jitter),
            4,
        )

    def _pick_non_repeating(self, pool: list[int], previous: int | None) -> int:
        if not pool:
            return DEFAULT_IDLE_POOL[0]
        if len(pool) > 1 and previous is not None:
            candidates = [c for c in pool if c != previous]
            if candidates:
                return random.choice(candidates)
        return random.choice(pool)

    def next_idle_action(self) -> dict[str, Any]:
        """Pick the next idle clip (avoiding immediate repeat) with randomized hold & speed."""
        audiotype = self._pick_non_repeating(self.idle_pool, self._last_idle_audiotype)
        self._last_idle_audiotype = audiotype
        self.last_audiotype = audiotype
        self.last_gesture = "idle"
        self.idle_switches += 1

        hold_sec = round(
            random.uniform(self.idle_switch_min_sec, self.idle_switch_max_sec), 2
        )
        return {
            "gesture_id": "idle",
            "audiotype": audiotype,
            "hold_sec": hold_sec,
            "speed_factor": self._random_speed_factor(),
            "transition_mode": self.transition_mode,
            "transition_frames": self.transition_frames,
        }

    def resolve_gesture(self, gesture_id: str, emotion: str = "neutral") -> dict[str, Any]:
        """Resolve a gesture_id to an audiotype, falling back to idle_pool."""
        key = (gesture_id or "idle").strip().lower()
        pool = self.gesture_pools.get(key)
        if not pool:
            pool = self.idle_pool
            resolved_gesture = "idle"
        else:
            resolved_gesture = key

        audiotype = self._pick_non_repeating(pool, self.last_audiotype)
        self.last_audiotype = audiotype
        self.last_gesture = resolved_gesture
        if resolved_gesture == "idle":
            self._last_idle_audiotype = audiotype

        return {
            "gesture_id": resolved_gesture,
            "emotion": emotion or "neutral",
            "audiotype": audiotype,
            "speed_factor": self._random_speed_factor(),
            "transition_mode": self.transition_mode,
            "transition_frames": self.transition_frames,
        }

    def status(self) -> dict[str, Any]:
        """Return current motion controller state."""
        return {
            "enabled": self.enabled,
            "last_audiotype": self.last_audiotype,
            "last_gesture": self.last_gesture,
            "idle_switches": self.idle_switches,
            "transition_mode": self.transition_mode,
            "transition_frames": self.transition_frames,
        }
