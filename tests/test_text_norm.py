"""Unit tests for voice/text_norm.py (Vietnamese normalization & streaming chunking)."""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from voice import normalize_vi_text, split_for_streaming
from voice.text_norm import _fallback_normalize_vi, int_to_vi_words


class TestUnicodeAndCleaning:
    def test_unicode_nfc_normalization(self) -> None:
        # NFD decomposed Vietnamese text
        raw_nfd = unicodedata.normalize("NFD", "Xin chào mọi người, tiếng Việt chuẩn dấu!")
        assert raw_nfd != unicodedata.normalize("NFC", raw_nfd)

        result = normalize_vi_text(raw_nfd)
        assert result == unicodedata.normalize("NFC", result)
        assert "Xin chào mọi người, tiếng Việt chuẩn dấu!" == result

    def test_strip_urls_markdown_and_emojis(self) -> None:
        raw = (
            "### **Chào mừng** _mọi người_ ~~đến với~~ `livestream` hôm nay! 🎉🔥✨ "
            "Xem chi tiết tại [cửa hàng](https://example.com/shop) hoặc "
            "https://shop.vn/deal-hot và www.example.org/promo nhé 😊👍"
        )
        result = normalize_vi_text(raw)

        # No URLs, markdown chars, or emojis remain
        assert "https://" not in result
        assert "www." not in result
        for ch in ("*", "#", "`", "_", "~", "🎉", "🔥", "✨", "😊", "👍"):
            assert ch not in result

        # Readable text including markdown link label is preserved
        assert "Chào mừng" in result
        assert "mọi người" in result
        assert "livestream" in result
        assert "cửa hàng" in result

    def test_empty_and_whitespace_input(self) -> None:
        assert normalize_vi_text("") == ""
        assert normalize_vi_text("   \n\t  ") == ""
        assert normalize_vi_text("🎉🔥✨") == ""


class TestLivestreamAbbreviations:
    def test_slang_expansion_case_insensitive(self) -> None:
        raw = "SP này giá 150k, cmt ngay hoặc IB để đc freeship nhé, ko lo về giá!"
        result = normalize_vi_text(raw).lower()

        assert "sản phẩm" in result
        assert "một trăm năm mươi nghìn" in result
        assert "bình luận" in result
        assert "nhắn tin" in result
        assert "được" in result
        assert "miễn phí vận chuyển" in result
        assert "không" in result

        # Abbreviations themselves should be replaced
        words = result.split()
        for abbr in ("sp", "cmt", "ib", "đc", "freeship", "ko", "150k"):
            assert abbr not in words

    def test_inbox_dc_and_currency_variants(self) -> None:
        raw = "Bạn inbox shop dc giảm 50K vnđ, tổng chỉ còn 200.000 VND thôi."
        result = normalize_vi_text(raw).lower()

        assert "nhắn tin" in result
        assert "được" in result
        assert "năm mươi nghìn đồng" in result
        assert "hai trăm nghìn đồng" in result

    def test_word_boundary_no_false_positives(self) -> None:
        # 'ko' inside 'koko', 'sp' inside 'sport', '150kg' should not trigger 'k'
        raw = "Áo sport màu xanh nặng 150kg rất bền."
        result = normalize_vi_text(raw).lower()
        assert "sport" in result
        assert "sản phẩm" not in result
        assert "nghìn" not in result


class TestVietnameseNumbersDatesTimes:
    def test_plan_benchmark_sentence(self) -> None:
        """Verify Plan Phase 2 checklist sentence: '280.000 VNĐ ngày 15/12/2026 giảm 20%'."""
        raw = "280.000 VNĐ ngày 15/12/2026 giảm 20%"
        result = normalize_vi_text(raw).lower()

        assert "hai trăm tám mươi nghìn đồng" in result
        assert "ngày mười lăm tháng mười hai năm hai nghìn không trăm hai mươi sáu" in result
        assert "giảm hai mươi phần trăm" in result
        # No raw digits or % left
        assert not any(ch.isdigit() for ch in result)
        assert "%" not in result

    def test_time_formats(self) -> None:
        raw = "Livestream bắt đầu lúc 19h30 và kết thúc lúc 21:05, hẹn gặp lúc 8h nhé."
        result = normalize_vi_text(raw).lower()

        assert "mười chín giờ ba mươi phút" in result
        assert "hai mươi mốt giờ năm phút" in result
        assert "tám giờ" in result

    def test_int_to_vi_words_edge_cases(self) -> None:
        assert int_to_vi_words(0) == "không"
        assert int_to_vi_words(15) == "mười lăm"
        assert int_to_vi_words(21) == "hai mươi mốt"
        assert int_to_vi_words(25) == "hai mươi lăm"
        assert int_to_vi_words(105) == "một trăm linh năm"
        assert int_to_vi_words(280000) == "hai trăm tám mươi nghìn"
        assert int_to_vi_words(1250000) == "một triệu hai trăm năm mươi nghìn"
        assert int_to_vi_words(2026) == "hai nghìn không trăm hai mươi sáu"

    def test_fallback_normalizer_directly(self) -> None:
        out = _fallback_normalize_vi("Giá 280.000 đồng ngày 15/12/2026 giảm 20% lúc 19h30.")
        assert "hai trăm tám mươi nghìn đồng" in out
        assert "ngày mười lăm tháng mười hai năm hai nghìn không trăm hai mươi sáu" in out
        assert "giảm hai mươi phần trăm" in out
        assert "mười chín giờ ba mươi phút" in out

    def test_vietnamese_phone_numbers(self) -> None:
        raw_plain = "Gọi hotline 0901234567 ngay nhé."
        res_plain = normalize_vi_text(raw_plain).lower()
        assert "không chín không một hai ba bốn năm sáu bảy" in res_plain
        assert not any(ch.isdigit() for ch in res_plain)

        raw_dotted = "Liên hệ 0912.345.678 hoặc 0912 345 678 để đặt hàng."
        res_dotted = normalize_vi_text(raw_dotted).lower()
        assert res_dotted.count("không chín một hai ba bốn năm sáu bảy tám") == 2
        assert "." not in res_dotted.rstrip(".")

    def test_slash_ratios_like_24_7(self) -> None:
        raw = "Hỗ trợ khách hàng 24/7 và đạt điểm 10/10."
        result = normalize_vi_text(raw).lower()
        assert "hai mươi bốn trên bảy" in result
        assert "mười trên mười" in result
        assert "/" not in result

    def test_negative_numbers_without_breaking_hyphens(self) -> None:
        raw = "Nhiệt độ -5 độ C, chuẩn âm thanh -18,5 dB, song ngữ Anh-Việt."
        result = normalize_vi_text(raw)
        assert "âm năm độ C" in result
        assert "âm mười tám phẩy năm" in result
        assert "Anh-Việt" in result
        assert "-năm" not in result


class TestSplitForStreaming:
    def test_empty_input(self) -> None:
        assert split_for_streaming("") == []
        assert split_for_streaming("   ") == []

    def test_short_sentence_preserved(self) -> None:
        short = "Xin chào mọi người!"
        chunks = split_for_streaming(short, min_words=8, max_words=28)
        assert chunks == [short]

    def test_first_chunk_8_to_15_and_subsequent_8_to_28(self) -> None:
        text = (
            "Xin chào mọi người đang xem buổi phát trực tiếp tối nay nhé! "
            "Hôm nay mình sẽ giới thiệu bộ sản phẩm chăm sóc da cực kỳ dịu nhẹ, "
            "phù hợp với mọi loại da kể cả da nhạy cảm nhất. "
            "Nếu các bạn có bất kỳ thắc mắc nào về công dụng hay cách sử dụng, "
            "hãy để lại bình luận ngay bên dưới để mình giải đáp trực tiếp cho mọi người nha."
        )
        chunks = split_for_streaming(text, min_words=8, max_words=28, first_chunk_max_words=15)

        assert len(chunks) >= 2
        # Exact word preservation
        assert " ".join(chunks).split() == text.split()

        first_wc = len(chunks[0].split())
        assert 8 <= first_wc <= 15, f"First chunk has {first_wc} words: {chunks[0]!r}"

        for idx, chunk in enumerate(chunks[1:], start=1):
            wc = len(chunk.split())
            assert 8 <= wc <= 28, f"Chunk {idx} has {wc} words: {chunk!r}"

    def test_long_paragraph_45_plus_words_without_punctuation(self) -> None:
        words = [f"từ{i}" for i in range(1, 51)]  # 50 words, no punctuation
        text = " ".join(words)

        chunks = split_for_streaming(text, min_words=8, max_words=28, first_chunk_max_words=15)

        assert len(chunks) >= 2
        assert " ".join(chunks).split() == words

        first_wc = len(chunks[0].split())
        assert 8 <= first_wc <= 15

        for chunk in chunks[1:]:
            wc = len(chunk.split())
            assert 8 <= wc <= 28

    def test_long_paragraph_45_plus_words_with_commas(self) -> None:
        text = (
            "Chào mừng cả nhà đã quay trở lại với phiên phát trực tiếp đặc biệt hôm nay, "
            "chương trình ưu đãi giảm hai mươi phần trăm chỉ áp dụng duy nhất trong khung giờ vàng, "
            "đơn hàng từ hai trăm tám mươi nghìn đồng sẽ được miễn phí vận chuyển toàn quốc, "
            "các bạn nhanh tay nhắn tin hoặc để lại bình luận ngay bên dưới để được tư vấn nhé."
        )
        assert len(text.split()) >= 45

        chunks = split_for_streaming(text, min_words=8, max_words=28, first_chunk_max_words=15)

        assert len(chunks) >= 2
        assert " ".join(chunks).split() == text.split()

        first_wc = len(chunks[0].split())
        assert 8 <= first_wc <= 15
        for chunk in chunks[1:]:
            wc = len(chunk.split())
            assert 8 <= wc <= 28
