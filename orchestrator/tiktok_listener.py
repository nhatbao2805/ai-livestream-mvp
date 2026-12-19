"""TikTok LIVE listener bridge, LiveEvent model, and EventPriorityQueue."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

try:
    from TikTokLive import TikTokLiveClient  # type: ignore[import-not-found]
    from TikTokLive.events import (  # type: ignore[import-not-found]
        CommentEvent,
        GiftEvent,
        JoinEvent,
    )

    TIKTOK_LIVE_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    TikTokLiveClient = None  # type: ignore[assignment]
    CommentEvent = None  # type: ignore[assignment]
    GiftEvent = None  # type: ignore[assignment]
    JoinEvent = None  # type: ignore[assignment]
    TIKTOK_LIVE_AVAILABLE = False

BUYING_INTENT_KEYWORDS: tuple[str, ...] = (
    "giá",
    "size",
    "ship",
    "còn hàng",
    "link",
    "mua",
    "giảm giá",
)


def classify_priority(
    event_type: str,
    text: str = "",
    diamond_value: int = 0,
    is_admin: bool = False,
    high_value_diamond_threshold: int = 10,
) -> int:
    """Classify a TikTok LIVE event into P0..P3 priority levels.

    0 = P0: high-value gift or admin command
    1 = P1: buying intent comment (giá, size, ship, còn hàng, link, mua, giảm giá)
    2 = P2: general chat
    3 = P3: idle / join
    """
    etype = (event_type or "").lower()
    if is_admin or etype == "admin":
        return 0
    if etype == "gift" and diamond_value >= high_value_diamond_threshold:
        return 0
    if etype in ("join", "idle"):
        return 3

    lowered = (text or "").lower()
    if any(kw in lowered for kw in BUYING_INTENT_KEYWORDS):
        return 1
    return 2


@dataclass
class LiveEvent:
    """Normalized TikTok LIVE event."""

    priority: int
    event_type: str
    username: str
    text: str
    gift_name: str = ""
    diamond_value: int = 0
    timestamp: float = field(default_factory=time.time)


class EventPriorityQueue:
    """Async priority queue with TTL drop, per-user P2 cooldown, and text dedup."""

    def __init__(
        self,
        ttl_seconds: float = 20.0,
        p2_cooldown_seconds: float = 8.0,
        dedup_window_seconds: float = 30.0,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.p2_cooldown_seconds = p2_cooldown_seconds
        self.dedup_window_seconds = dedup_window_seconds
        self._queue: asyncio.PriorityQueue[tuple[int, float, int, LiveEvent]] = (
            asyncio.PriorityQueue()
        )
        self._seq = 0
        self._user_p2_last_seen: dict[str, float] = {}
        self._text_last_seen: dict[str, float] = {}

    def _is_expired(self, event: LiveEvent, now: float) -> bool:
        return (now - event.timestamp) > self.ttl_seconds

    def _prune_caches(self, now: float) -> None:
        self._user_p2_last_seen = {
            u: ts
            for u, ts in self._user_p2_last_seen.items()
            if (now - ts) <= self.p2_cooldown_seconds
        }
        self._text_last_seen = {
            t: ts
            for t, ts in self._text_last_seen.items()
            if (now - ts) <= self.dedup_window_seconds
        }

    async def put(self, event: LiveEvent) -> bool:
        """Enqueue an event if it passes TTL, cooldown, and dedup checks."""
        now = time.time()
        if self._is_expired(event, now):
            return False

        self._prune_caches(now)

        # Per-user cooldown for P2 general chat
        if event.priority == 2 and event.username:
            last_user_ts = self._user_p2_last_seen.get(event.username)
            if last_user_ts is not None and (now - last_user_ts) < self.p2_cooldown_seconds:
                return False

        # Duplicate text dedup within dedup_window_seconds (skip dedup for P0)
        normalized_text = (event.text or "").strip().lower()
        if event.priority > 0 and normalized_text:
            last_text_ts = self._text_last_seen.get(normalized_text)
            if last_text_ts is not None and (now - last_text_ts) < self.dedup_window_seconds:
                return False
            self._text_last_seen[normalized_text] = now

        if event.priority == 2 and event.username:
            self._user_p2_last_seen[event.username] = now

        self._seq += 1
        await self._queue.put((event.priority, event.timestamp, self._seq, event))
        return True

    async def get(self, timeout: float | None = None) -> LiveEvent | None:
        """Pop the highest-priority non-expired event, or None on timeout."""
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while True:
            remaining: float | None = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
            try:
                if remaining is not None:
                    _, _, _, event = await asyncio.wait_for(
                        self._queue.get(), timeout=remaining
                    )
                else:
                    _, _, _, event = await self._queue.get()
            except asyncio.TimeoutError:
                return None

            if self._is_expired(event, time.time()):
                continue
            return event

    def qsize(self) -> int:
        return self._queue.qsize()

    def empty(self) -> bool:
        return self._queue.empty()


class TikTokLiveBridge:
    """Graceful wrapper around optional TikTokLiveClient."""

    def __init__(
        self,
        queue: EventPriorityQueue | None = None,
        high_value_diamond_threshold: int = 10,
    ) -> None:
        self.queue = queue or EventPriorityQueue()
        self.high_value_diamond_threshold = high_value_diamond_threshold
        self._client: Any = None
        self._task: asyncio.Task[Any] | None = None
        self._unique_id: str | None = None
        self._running: bool = False

    async def start(self, unique_id: str) -> dict[str, Any]:
        """Start listening to a TikTok LIVE room, or return graceful fallback."""
        self._unique_id = unique_id
        if not TIKTOK_LIVE_AVAILABLE or TikTokLiveClient is None:
            msg = (
                "TikTokLive package is not installed; "
                "TikTokLiveBridge running in graceful fallback mode."
            )
            logger.warning(msg)
            self._running = False
            return {
                "ok": False,
                "running": False,
                "available": False,
                "unique_id": unique_id,
                "message": msg,
            }

        if self._running:
            return {
                "ok": True,
                "running": True,
                "available": True,
                "unique_id": self._unique_id,
                "message": "TikTokLiveBridge is already running.",
            }

        client = TikTokLiveClient(unique_id=unique_id)

        if CommentEvent is not None:
            @client.on(CommentEvent)
            async def _on_comment(event: Any) -> None:
                text = getattr(event, "comment", "") or ""
                username = getattr(getattr(event, "user", None), "nickname", "") or "viewer"
                priority = classify_priority("comment", text=text)
                await self.queue.put(
                    LiveEvent(
                        priority=priority,
                        event_type="comment",
                        username=username,
                        text=text,
                    )
                )

        if GiftEvent is not None:
            @client.on(GiftEvent)
            async def _on_gift(event: Any) -> None:
                username = getattr(getattr(event, "user", None), "nickname", "") or "viewer"
                gift = getattr(event, "gift", None)
                gift_name = getattr(gift, "name", "") or "gift"
                diamonds = int(getattr(gift, "diamond_count", 0) or 0)
                priority = classify_priority(
                    "gift",
                    diamond_value=diamonds,
                    high_value_diamond_threshold=self.high_value_diamond_threshold,
                )
                await self.queue.put(
                    LiveEvent(
                        priority=priority,
                        event_type="gift",
                        username=username,
                        text=f"sent {gift_name}",
                        gift_name=gift_name,
                        diamond_value=diamonds,
                    )
                )

        if JoinEvent is not None:
            @client.on(JoinEvent)
            async def _on_join(event: Any) -> None:
                username = getattr(getattr(event, "user", None), "nickname", "") or "viewer"
                await self.queue.put(
                    LiveEvent(
                        priority=3,
                        event_type="join",
                        username=username,
                        text="joined the live",
                    )
                )

        self._client = client
        self._running = True
        self._task = asyncio.create_task(client.start())
        return {
            "ok": True,
            "running": True,
            "available": True,
            "unique_id": unique_id,
            "message": f"Connected TikTokLiveBridge for @{unique_id}.",
        }

    async def stop(self) -> dict[str, Any]:
        """Stop the TikTok LIVE listener if active."""
        if self._client is not None:
            disconnect = getattr(self._client, "disconnect", None)
            if callable(disconnect):
                res = disconnect()
                if asyncio.iscoroutine(res):
                    await res
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._client = None
        self._task = None
        self._running = False
        return {
            "ok": True,
            "running": False,
            "available": TIKTOK_LIVE_AVAILABLE,
            "unique_id": self._unique_id,
            "message": "TikTokLiveBridge stopped.",
        }

    def status(self) -> dict[str, Any]:
        """Return current bridge status."""
        return {
            "available": TIKTOK_LIVE_AVAILABLE,
            "running": self._running,
            "unique_id": self._unique_id,
            "queue_size": self.queue.qsize(),
        }
