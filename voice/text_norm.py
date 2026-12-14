"""Vietnamese text normalization and streaming sentence chunking for VieNeu-TTS.

Provides:
- ``normalize_vi_text(text)``: Unicode NFC normalization, URL/Markdown/emoji cleanup,
  livestream slang expansion, and Vietnamese number/date/time/currency/percentage
  verbalization via ``soe_vinorm`` (with fallback to ``vinorm`` and a pure-Python
  Vietnamese normalizer).
- ``split_for_streaming(text, min_words=8, max_words=28, first_chunk_max_words=15)``:
  Clause-aware text chunker optimizing TTFA with a shorter first chunk (8–15 words)
  and balanced subsequent chunks (8–28 words) without losing any words.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded external Vietnamese normalizer (soe-vinorm -> vinorm -> fallback)
# ---------------------------------------------------------------------------
_EXTERNAL_NORMALIZER: Optional[Callable[[str], str]] = None
_NORMALIZER_INITIALIZED: bool = False
_NORMALIZER_BACKEND: str = "fallback"


def _init_external_normalizer() -> Optional[Callable[[str], str]]:
    """Initialize soe_vinorm or vinorm once, falling back to pure-Python regex."""
    global _EXTERNAL_NORMALIZER, _NORMALIZER_INITIALIZED, _NORMALIZER_BACKEND

    if _NORMALIZER_INITIALIZED:
        return _EXTERNAL_NORMALIZER

    _NORMALIZER_INITIALIZED = True

    try:
        from soe_vinorm import SoeNormalizer  # type: ignore

        normalizer = SoeNormalizer()
        _EXTERNAL_NORMALIZER = normalizer.normalize
        _NORMALIZER_BACKEND = "soe_vinorm"
        return _EXTERNAL_NORMALIZER
    except Exception:
        pass

    try:
        from vinorm import TTSnorm  # type: ignore

        _EXTERNAL_NORMALIZER = TTSnorm
        _NORMALIZER_BACKEND = "vinorm"
        return _EXTERNAL_NORMALIZER
    except Exception:
        pass

    _EXTERNAL_NORMALIZER = None
    _NORMALIZER_BACKEND = "fallback"
    return None


# ---------------------------------------------------------------------------
# Cleaning regexes (URL, Markdown, Emoji / unreadable symbols)
# ---------------------------------------------------------------------------
_RE_MD_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.|/)?[^)]+\)")
_RE_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_RE_MD_CODE_FENCE = re.compile(r"```[\s\S]*?```")
_RE_MD_CHARS = re.compile(r"[*#`~_]+")
_RE_MD_QUOTE_BULLET = re.compile(r"(?m)^\s*(?:>+|\-\s+|\+\s+)")

# Emoji and pictograph ranges
_RE_EMOJI = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F700-\U0001F77F"  # alchemical symbols
    "\U0001F780-\U0001F7FF"  # geometric shapes extended
    "\U0001F800-\U0001F8FF"  # supplemental arrows-C
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FA6F"  # chess symbols
    "\U0001FA70-\U0001FAFF"  # symbols & pictographs extended-A
    "\U00002600-\U000027BF"  # misc symbols & dingbats
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero width joiner
    "\U000020E3"             # combining enclosing keycap
    "]+",
    flags=re.UNICODE,
)

# Allowed punctuation preserved for reading / chunking
_ALLOWED_PUNCT = set(".,!?;:-–—/()%:")

# Livestream slang & abbreviation rules (applied case-insensitively)
_RE_NUM_K = re.compile(r"(?<!\w)(\d+(?:[.,]\d+)?)\s*k(?!\w)", re.IGNORECASE)
_RE_CURRENCY_ATTACHED = re.compile(r"(?<=\d)\s*(?:vnđ|vnd|₫)(?!\w)", re.IGNORECASE)
_RE_CURRENCY_STANDALONE = re.compile(r"(?<!\w)(?:vnđ|vnd|₫)(?!\w)", re.IGNORECASE)
_RE_CURRENCY_D_ATTACHED = re.compile(r"(?<=\d)đ(?!\w)", re.IGNORECASE)

_SLANG_PATTERNS: List[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\w)free\s*ship(?!\w)", re.IGNORECASE), "miễn phí vận chuyển"),
    (re.compile(r"(?<!\w)cmt(?!\w)", re.IGNORECASE), "bình luận"),
    (re.compile(r"(?<!\w)sp(?!\w)", re.IGNORECASE), "sản phẩm"),
    (re.compile(r"(?<!\w)(?:ib|inbox)(?!\w)", re.IGNORECASE), "nhắn tin"),
    (re.compile(r"(?<!\w)ko(?!\w)", re.IGNORECASE), "không"),
    (re.compile(r"(?<!\w)(?:đc|dc)(?!\w)", re.IGNORECASE), "được"),
]


def _strip_unreadable_chars(text: str) -> str:
    """Remove emojis and non-readable Unicode symbols while keeping Vietnamese letters."""
    text = _RE_EMOJI.sub(" ", text)
    cleaned: List[str] = []
    for ch in text:
        if ch.isspace():
            cleaned.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N") or ch in _ALLOWED_PUNCT:
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    return "".join(cleaned)


def _expand_livestream_slang(text: str) -> str:
    """Expand common Vietnamese livestream abbreviations with proper word boundaries."""
    # Currency & shorthand numbers first (before stripping/other rules)
    text = _RE_NUM_K.sub(r"\1 nghìn", text)
    text = _RE_CURRENCY_ATTACHED.sub(" đồng", text)
    text = _RE_CURRENCY_STANDALONE.sub("đồng", text)
    text = _RE_CURRENCY_D_ATTACHED.sub(" đồng", text)

    for pattern, replacement in _SLANG_PATTERNS:
        text = pattern.sub(replacement, text)

    return text


# ---------------------------------------------------------------------------
# Pure-Python Vietnamese Number / Date / Time / Percentage Normalizer
# ---------------------------------------------------------------------------
_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_SCALES = ("", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ")


def _read_three_digits(num: int, full_hundreds: bool = False) -> str:
    """Convert an integer 0..999 to Vietnamese words."""
    hundreds = num // 100
    tens = (num % 100) // 10
    units = num % 10

    parts: List[str] = []

    if hundreds > 0 or full_hundreds:
        parts.append(f"{_DIGITS[hundreds]} trăm")
        if tens == 0 and units > 0:
            parts.append("linh")

    if tens > 1:
        parts.append(f"{_DIGITS[tens]} mươi")
        if units == 1:
            parts.append("mốt")
        elif units == 5:
            parts.append("lăm")
        elif units > 0:
            parts.append(_DIGITS[units])
    elif tens == 1:
        parts.append("mười")
        if units == 5:
            parts.append("lăm")
        elif units > 0:
            parts.append(_DIGITS[units])
    else:
        if units > 0:
            parts.append(_DIGITS[units])
        elif not parts:
            parts.append("không")

    return " ".join(parts)


def int_to_vi_words(n: int) -> str:
    """Convert an integer to spoken Vietnamese words."""
    if n == 0:
        return "không"

    negative = n < 0
    n = abs(n)

    groups: List[int] = []
    while n > 0:
        groups.append(n % 1000)
        n //= 1000

    parts: List[str] = []
    top_idx = len(groups) - 1

    for idx in range(top_idx, -1, -1):
        val = groups[idx]
        if val == 0:
            continue
        is_highest = idx == top_idx
        chunk = _read_three_digits(val, full_hundreds=not is_highest)
        scale = _SCALES[idx] if idx < len(_SCALES) else ""
        if scale:
            parts.append(f"{chunk} {scale}")
        else:
            parts.append(chunk)

    result = " ".join(parts)
    return f"âm {result}" if negative else result


def _decimal_to_vi_words(int_part: str, frac_part: str) -> str:
    """Convert a decimal number (e.g. '12', '5') to Vietnamese words."""
    int_words = int_to_vi_words(int(int_part))
    if len(frac_part) <= 2 and not frac_part.startswith("0"):
        frac_words = int_to_vi_words(int(frac_part))
    else:
        frac_words = " ".join(_DIGITS[int(d)] for d in frac_part)
    return f"{int_words} phẩy {frac_words}"


# Fallback regexes
_RE_VN_PHONE = re.compile(
    r"(?<!\d)(0\d{2,3}(?:[.\s-]\d{3,4}){2}|0\d{9,10})(?!\d)"
)
_RE_DATE_DMY = re.compile(
    r"(?P<prefix>ngày\s+)?(?<!\d)(?P<day>\d{1,2})[/-](?P<month>\d{1,2})[/-](?P<year>\d{4})(?!\d)",
    re.IGNORECASE,
)
_RE_DATE_DM = re.compile(
    r"(?P<prefix>ngày\s+)(?P<day>\d{1,2})[/-](?P<month>\d{1,2})(?!\d|[/-]\d)",
    re.IGNORECASE,
)
_RE_RATIO = re.compile(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)")
_RE_TIME_H = re.compile(
    r"(?<!\d)(?P<hour>\d{1,2})\s*[hH](?P<minute>\d{1,2})?(?!\w)",
)
_RE_TIME_COLON = re.compile(
    r"(?<!\d)(?P<hour>\d{1,2}):(?P<minute>\d{2})(?!\d)",
)
_RE_NEGATIVE = re.compile(r"(?<!\w)-(?=\d)")
_RE_PERCENT = re.compile(
    r"(?<!\d)(?P<int>\d+)(?:[.,](?P<frac>\d+))?\s*%"
)
_RE_THOUSANDS = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d{3})+)(?!\d)")
_RE_DECIMAL = re.compile(r"(?<!\d)(\d+)[,.](\d+)(?!\d)")
_RE_INTEGER = re.compile(r"(?<!\d)(\d+)(?!\d)")


def _replace_vn_phone(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(1))
    if len(digits) not in (10, 11):
        return match.group(0)
    return " ".join(_DIGITS[int(d)] for d in digits)


def _replace_date_dmy(match: re.Match[str]) -> str:
    day = int(match.group("day"))
    month = int(match.group("month"))
    year = int(match.group("year"))
    if not (1 <= day <= 31 and 1 <= month <= 12 and 1000 <= year <= 2999):
        return match.group(0)
    prefix = match.group("prefix") or ""
    body = f"{int_to_vi_words(day)} tháng {int_to_vi_words(month)} năm {int_to_vi_words(year)}"
    if prefix:
        return f"{prefix}{body}"
    return f"ngày {body}"


def _replace_date_dm(match: re.Match[str]) -> str:
    day = int(match.group("day"))
    month = int(match.group("month"))
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return match.group(0)
    prefix = match.group("prefix") or ""
    return f"{prefix}{int_to_vi_words(day)} tháng {int_to_vi_words(month)}"


def _replace_ratio(match: re.Match[str]) -> str:
    left = int_to_vi_words(int(match.group(1)))
    right = int_to_vi_words(int(match.group(2)))
    return f"{left} trên {right}"


def _replace_time(match: re.Match[str]) -> str:
    hour = int(match.group("hour"))
    minute_str = match.group("minute")
    minute = int(minute_str) if minute_str is not None else 0
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return match.group(0)
    if minute_str is None or minute == 0:
        return f"{int_to_vi_words(hour)} giờ"
    return f"{int_to_vi_words(hour)} giờ {int_to_vi_words(minute)} phút"


def _replace_percent(match: re.Match[str]) -> str:
    int_part = match.group("int")
    frac_part = match.group("frac")
    if frac_part:
        return f"{_decimal_to_vi_words(int_part, frac_part)} phần trăm"
    return f"{int_to_vi_words(int(int_part))} phần trăm"


def _fallback_normalize_vi(text: str) -> str:
    """Pure-Python Vietnamese verbalizer for phones, dates, ratios, times, negatives, percentages, and numbers."""
    text = _RE_VN_PHONE.sub(_replace_vn_phone, text)
    text = _RE_DATE_DMY.sub(_replace_date_dmy, text)
    text = _RE_DATE_DM.sub(_replace_date_dm, text)
    text = _RE_RATIO.sub(_replace_ratio, text)
    text = _RE_TIME_H.sub(_replace_time, text)
    text = _RE_TIME_COLON.sub(_replace_time, text)
    text = _RE_NEGATIVE.sub("âm ", text)
    text = _RE_PERCENT.sub(_replace_percent, text)
    text = _RE_THOUSANDS.sub(
        lambda m: int_to_vi_words(int(m.group(1).replace(".", ""))), text
    )
    text = _RE_DECIMAL.sub(
        lambda m: _decimal_to_vi_words(m.group(1), m.group(2)), text
    )
    text = _RE_INTEGER.sub(lambda m: int_to_vi_words(int(m.group(1))), text)
    return text


def _cleanup_whitespace(text: str) -> str:
    """Collapse repeated whitespace and remove stray spaces before punctuation."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text


def normalize_vi_text(text: str) -> str:
    """Normalize Vietnamese text for TTS synthesis.

    Pipeline:
    1. Unicode NFC normalization.
    2. Strip URLs, Markdown formatting, emojis, and unreadable symbols.
    3. Expand common Vietnamese livestream abbreviations.
    4. Verbalize numbers, currency, dates, times, and percentages using
       ``soe_vinorm`` (falling back to ``vinorm`` or a pure-Python normalizer).
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Unicode NFC
    normalized = unicodedata.normalize("NFC", text)

    # 2. Strip Markdown links (keep label), code fences, URLs, Markdown symbols
    normalized = _RE_MD_CODE_FENCE.sub(" ", normalized)
    normalized = _RE_MD_LINK.sub(r"\1", normalized)
    normalized = _RE_URL.sub(" ", normalized)
    normalized = _RE_MD_QUOTE_BULLET.sub("", normalized)
    normalized = _RE_MD_CHARS.sub("", normalized)

    # 3. Expand livestream abbreviations before stripping currency symbols like ₫
    normalized = _expand_livestream_slang(normalized)

    # 4. Strip emojis and unreadable special characters
    normalized = _strip_unreadable_chars(normalized)
    normalized = _cleanup_whitespace(normalized)

    if not normalized:
        return ""

    # 5. Verbalize numbers, dates, times, percentages
    ext_normalizer = _init_external_normalizer()
    if ext_normalizer is not None:
        try:
            normalized = ext_normalizer(normalized)
        except Exception as exc:
            logger.warning(
                "External normalizer (%s) failed, using pure-Python fallback: %s",
                _NORMALIZER_BACKEND,
                exc,
            )
            normalized = _fallback_normalize_vi(normalized)
    else:
        normalized = _fallback_normalize_vi(normalized)

    # Ensure NFC and clean whitespace after external normalizer
    normalized = unicodedata.normalize("NFC", normalized)
    return _cleanup_whitespace(normalized)


# ---------------------------------------------------------------------------
# Streaming Text Chunker
# ---------------------------------------------------------------------------
_RE_CLAUSE = re.compile(r"[^.!?;:,]+(?:[.!?;:,]+|$)")
_SENTENCE_END_PUNCT = (".", "!", "?")


def _word_count(text: str) -> int:
    return len(text.split())


def _split_words_balanced(
    words: List[str],
    min_words: int,
    max_words: int,
    first_limit: int,
) -> List[str]:
    """Split a flat list of words into chunks respecting first_limit and [min_words, max_words]."""
    chunks: List[str] = []
    idx = 0
    total = len(words)

    while idx < total:
        remaining = total - idx
        limit = first_limit if not chunks else max_words

        if remaining <= limit:
            chunks.append(" ".join(words[idx:]))
            break

        # Avoid leaving a tail shorter than min_words when preventable
        if remaining - limit < min_words:
            take = max(min_words, remaining - min_words)
            take = min(take, limit)
            # If even taking min_words leaves < min_words, split evenly
            if remaining - take < min_words and remaining >= 2:
                take = remaining // 2
        else:
            take = limit

        chunks.append(" ".join(words[idx : idx + take]))
        idx += take

    return chunks


def split_for_streaming(
    text: str,
    min_words: int = 8,
    max_words: int = 28,
    first_chunk_max_words: int = 15,
) -> List[str]:
    """Split Vietnamese text into clause-aware chunks for low-latency streaming TTS.

    - Prioritizes a short first chunk (``min_words``..``first_chunk_max_words``,
      default 8–15 words) to minimize TTFA (Time To First Audio).
    - Subsequent chunks target ``min_words``..``max_words`` (default 8–28 words).
    - Never drops words for short inputs (< ``min_words``) or long unpunctuated text.
    """
    if not text or not isinstance(text, str):
        return []

    cleaned = _cleanup_whitespace(text)
    if not cleaned:
        return []

    if min_words < 1:
        min_words = 1
    if max_words < min_words:
        max_words = min_words
    first_limit = max(min_words, min(first_chunk_max_words, max_words))

    all_words = cleaned.split()
    if len(all_words) <= first_limit:
        return [cleaned]

    clauses = [c.strip() for c in _RE_CLAUSE.findall(cleaned) if c.strip()]
    if not clauses:
        return [cleaned]

    chunks: List[str] = []
    buffer_clauses: List[str] = []
    buffer_wc = 0

    def _current_limit() -> int:
        return first_limit if not chunks else max_words

    def _flush_buffer() -> None:
        nonlocal buffer_clauses, buffer_wc
        if buffer_clauses:
            chunks.append(" ".join(buffer_clauses))
            buffer_clauses = []
            buffer_wc = 0

    for clause in clauses:
        c_wc = _word_count(clause)
        limit = _current_limit()

        # If adding this clause fits within the current chunk's limit
        if buffer_wc + c_wc <= limit:
            buffer_clauses.append(clause)
            buffer_wc += c_wc

            # For chunk 0, emit early once we hit >= min_words on a sentence boundary
            if (
                not chunks
                and buffer_wc >= min_words
                and clause.endswith(_SENTENCE_END_PUNCT)
            ):
                _flush_buffer()
            continue

        # Adding this clause would exceed limit
        if buffer_wc >= min_words:
            _flush_buffer()
            limit = _current_limit()
            if c_wc <= limit:
                buffer_clauses.append(clause)
                buffer_wc = c_wc
                continue
            # Single clause still exceeds limit -> split on word boundaries
            sub_chunks = _split_words_balanced(
                clause.split(),
                min_words=min_words,
                max_words=max_words,
                first_limit=_current_limit(),
            )
            if len(sub_chunks) > 1:
                chunks.extend(sub_chunks[:-1])
                buffer_clauses = [sub_chunks[-1]]
                buffer_wc = _word_count(sub_chunks[-1])
            else:
                buffer_clauses = sub_chunks
                buffer_wc = _word_count(sub_chunks[0])
        else:
            # Buffer has < min_words; combine with clause and split cleanly
            combined_words = (" ".join(buffer_clauses + [clause])).split()
            buffer_clauses = []
            buffer_wc = 0
            sub_chunks = _split_words_balanced(
                combined_words,
                min_words=min_words,
                max_words=max_words,
                first_limit=_current_limit(),
            )
            if len(sub_chunks) > 1:
                chunks.extend(sub_chunks[:-1])
                buffer_clauses = [sub_chunks[-1]]
                buffer_wc = _word_count(sub_chunks[-1])
            else:
                buffer_clauses = sub_chunks
                buffer_wc = _word_count(sub_chunks[0])

    _flush_buffer()

    # Post-pass: if the final chunk is shorter than min_words, merge or rebalance with previous
    if len(chunks) >= 2 and _word_count(chunks[-1]) < min_words:
        prev_limit = first_limit if len(chunks) == 2 else max_words
        prev_wc = _word_count(chunks[-2])
        last_wc = _word_count(chunks[-1])

        if prev_wc + last_wc <= prev_limit:
            chunks[-2] = f"{chunks[-2]} {chunks[-1]}"
            chunks.pop()
        else:
            combined_words = f"{chunks[-2]} {chunks[-1]}".split()
            rebalanced = _split_words_balanced(
                combined_words,
                min_words=min_words,
                max_words=max_words,
                first_limit=prev_limit,
            )
            chunks = chunks[:-2] + rebalanced

    return chunks
