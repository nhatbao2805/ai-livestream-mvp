"""Deterministic (<5ms) policy guardrail for TikTok LIVE & Shop compliance."""

from __future__ import annotations

import re
from typing import Any

SAFE_REDIRECT_PHRASE = "nhấn vào giỏ hàng góc trái màn hình nhé ạ"
SAFE_CLAIM_PHRASE = "hỗ trợ hiệu quả tùy cơ địa từng người nhé ạ"
SAFE_FALLBACK_TEXT = (
    "Mời cả nhà nhấn vào giỏ hàng góc trái màn hình để xem chi tiết sản phẩm nhé ạ!"
)

_EXTERNAL_PLATFORM_RE = re.compile(
    r"\b(?:shopee|lazada|tiki|sendo|zalo|facebook|fb|instagram|telegram|whatsapp)\b",
    re.IGNORECASE,
)

_URL_RE = re.compile(
    r"(?:https?://\S+|\b(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|vn)\b(?:/\S*)?)",
    re.IGNORECASE,
)

_VN_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+84[\s.\-]?\d{9}|0\d{9})(?!\d)"
)

_PROHIBITED_CLAIMS_RE = re.compile(
    r"(?:chữa\s+khỏi\s+100%|cam\s+kết\s+100%|trị\s+dứt\s+điểm|đảm\s+bảo\s+khỏi\s+bệnh)",
    re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"\s+")


def sanitize_for_tiktok(
    text: str,
    extra_banned: list[str] | None = None,
) -> dict[str, Any]:
    """Check and sanitize text against TikTok LIVE & Shop policy rules.

    Returns:
        dict with keys:
            - safe_text (str): Sanitized Vietnamese text safe for TTS/chat.
            - blocked (bool): True if any policy violation was detected.
            - reasons (list[str]): List of violation reason codes/details.
    """
    if not text or not text.strip():
        return {"safe_text": text or "", "blocked": False, "reasons": []}

    reasons: list[str] = []
    working = text

    if _URL_RE.search(working):
        reasons.append("external_url")
        working = _URL_RE.sub(SAFE_REDIRECT_PHRASE, working)

    if _VN_PHONE_RE.search(working):
        reasons.append("phone_number")
        working = _VN_PHONE_RE.sub(SAFE_REDIRECT_PHRASE, working)

    if _EXTERNAL_PLATFORM_RE.search(working):
        reasons.append("external_platform")
        working = _EXTERNAL_PLATFORM_RE.sub(SAFE_REDIRECT_PHRASE, working)

    if _PROHIBITED_CLAIMS_RE.search(working):
        reasons.append("prohibited_medical_or_absolute_claim")
        working = _PROHIBITED_CLAIMS_RE.sub(SAFE_CLAIM_PHRASE, working)

    if extra_banned:
        for term in extra_banned:
            cleaned_term = term.strip()
            if not cleaned_term:
                continue
            pattern = re.compile(re.escape(cleaned_term), re.IGNORECASE)
            if pattern.search(working):
                reasons.append(f"extra_banned:{cleaned_term.lower()}")
                working = pattern.sub(SAFE_REDIRECT_PHRASE, working)

    if not reasons:
        return {"safe_text": text, "blocked": False, "reasons": []}

    # Collapse repeated redirect phrases if multiple violations were adjacent
    dup_phrase_re = re.compile(
        rf"(?:{re.escape(SAFE_REDIRECT_PHRASE)}[\s,;:\-/]*){{2,}}",
        re.IGNORECASE,
    )
    working = dup_phrase_re.sub(f"{SAFE_REDIRECT_PHRASE} ", working)
    working = _WHITESPACE_RE.sub(" ", working).strip()

    # If the entire original text was essentially just the offending token(s), use clean fallback
    stripped_without_phrases = (
        working.replace(SAFE_REDIRECT_PHRASE, "")
        .replace(SAFE_CLAIM_PHRASE, "")
        .strip(" .,!?;:-_/()[]{}")
    )
    if len(stripped_without_phrases) < 3:
        working = SAFE_FALLBACK_TEXT

    return {
        "safe_text": working,
        "blocked": True,
        "reasons": reasons,
    }
