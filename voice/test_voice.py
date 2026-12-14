"""CLI benchmark & quality test runner for VieNeu-TTS service (`voice/tts_service.py`).

Sends 10 challenging Vietnamese livestream sentences (6 tones, currency, dates,
promotions, English-Vietnamese bilingual, interactive questions, long ~45-word
passage, bilabial lip-sync phonemes b/p/m/o/u, confusing hỏi/ngã tones) to
`POST /tts`, saves 16kHz Mono WAV files to `outputs/voice_tests/`, and prints
an acceptance table (`RTF`, `TTFA_ms`, `Duration`, `PASS/FAIL`).

Usage:
    python voice/test_voice.py --url http://127.0.0.1:8001 --device cpu
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

TEST_CASES: list[tuple[str, str, str]] = [
    (
        "01_six_tones",
        "6 thanh điệu chuẩn",
        "Xin chào mọi người đang xem buổi phát trực tiếp hôm nay, mình sẽ chia sẻ những thông tin hữu ích và giải đáp ngay mọi thắc mắc của các bạn nhé.",
    ),
    (
        "02_currency_vnd",
        "Số tiền 280.000 VNĐ",
        "Sản phẩm này hôm nay có giá ưu đãi chỉ 280.000 VNĐ, tiết kiệm ngay 150k so với giá gốc ngoài cửa hàng ạ.",
    ),
    (
        "03_date_time",
        "Ngày giờ 15/12/2026",
        "Chương trình ưu đãi đặc biệt diễn ra vào ngày 15/12/2026 từ 19h30 đến 21h00, mọi người nhớ đặt lịch kẻo lỡ nhé.",
    ),
    (
        "04_promo_slang",
        "Khuyến mãi 20% freeship",
        "Chốt đơn ngay trên live được giảm 20% freeship toàn quốc, bạn nào quan tâm cứ cmt số điện thoại hoặc ib cho shop nhé.",
    ),
    (
        "05_bilingual_en_vi",
        "Song ngữ Anh-Việt",
        "Phiên bản livestream AI mới tích hợp WebRTC độ trễ thấp, hỗ trợ full HD và streaming mượt mà trên trình duyệt Chrome.",
    ),
    (
        "06_live_question",
        "Câu hỏi livestream",
        "Không biết các bạn ở Hà Nội và Thành phố Hồ Chí Minh nghe giọng mình có rõ không ạ? Nếu rõ hãy thả tim giúp mình nhé!",
    ),
    (
        "07_long_45_words",
        "Đoạn dài ~45 từ",
        "Cảm ơn hơn hai trăm khán giả đã đồng hành cùng buổi phát sóng trực tiếp tối nay. Nếu các bạn còn câu hỏi nào về chính sách bảo hành, đổi trả trong bảy ngày hoặc hướng dẫn sử dụng chi tiết, cứ để lại bình luận bên dưới để mình tư vấn ngay lập tức nhé.",
    ),
    (
        "08_bilabial_lipsync",
        "Âm bật môi b/p/m/o/u",
        "Bốn phương mười hướng, mua bún bò buổi sáng bốn mươi nghìn đồng.",
    ),
    (
        "09_hoi_nga_tones",
        "Thanh hỏi/ngã khó",
        "Bữa trưa bãi biển bão bùng, vẫn giữ vững niềm tin để sửa chữa những lỗi nhỏ nhất cho sản phẩm hoàn hảo hơn.",
    ),
    (
        "10_order_closing",
        "Mã đơn & chốt live",
        "Mọi thắc mắc về đơn hàng mã 2026 hoặc hỗ trợ kỹ thuật 24/7, các bạn cứ nhắn tin trực tiếp. Chúc cả nhà một buổi tối thật vui vẻ và ngủ ngon nhé!",
    ),
]


@dataclass
class CaseResult:
    index: int
    slug: str
    label: str
    ttfa_ms: float
    gen_ms: float
    rtf: float
    duration_sec: float
    sample_rate: int
    channels: int
    passed: bool
    error: Optional[str] = None


def inspect_wav(wav_bytes: bytes) -> tuple[int, int, int, float]:
    """Return (sample_rate, channels, sampwidth, duration_sec) from WAV bytes."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.getnframes()
        duration = frames / float(sr) if sr > 0 else 0.0
    return sr, ch, sw, duration


def run_voice_tests(
    base_url: str,
    voice: str,
    output_dir: Path,
    rtf_threshold: float,
    ttfa_threshold_ms: float,
    timeout: float = 60.0,
) -> list[CaseResult]:
    """Execute all 10 Vietnamese TTS test cases against `POST /tts`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    endpoint = f"{base_url.rstrip('/')}/tts"
    results: list[CaseResult] = []

    with httpx.Client(timeout=timeout) as client:
        for idx, (slug, label, text) in enumerate(TEST_CASES, start=1):
            try:
                resp = client.post(
                    endpoint,
                    json={
                        "text": text,
                        "voice": voice,
                        "sample_rate": 16000,
                        "normalize": True,
                    },
                )
                resp.raise_for_status()

                wav_bytes = resp.content
                sr, ch, sw, duration = inspect_wav(wav_bytes)

                out_file = output_dir / f"{slug}.wav"
                out_file.write_bytes(wav_bytes)

                ttfa_ms = float(resp.headers.get("X-TTFA-Ms", "0"))
                gen_ms = float(resp.headers.get("X-Gen-Ms", "0"))
                rtf = float(resp.headers.get("X-RTF", "0"))

                valid_wav = sr == 16000 and ch == 1 and sw == 2 and duration > 0
                passed = (
                    valid_wav
                    and rtf < rtf_threshold
                    and ttfa_ms < ttfa_threshold_ms
                )
                err = None
                if not valid_wav:
                    err = f"Invalid WAV ({sr}Hz, ch={ch}, sw={sw}, dur={duration:.2f}s)"
                elif rtf >= rtf_threshold:
                    err = f"RTF {rtf:.3f} >= {rtf_threshold}"
                elif ttfa_ms >= ttfa_threshold_ms:
                    err = f"TTFA {ttfa_ms:.1f}ms >= {ttfa_threshold_ms:.0f}ms"

                results.append(
                    CaseResult(
                        index=idx,
                        slug=slug,
                        label=label,
                        ttfa_ms=ttfa_ms,
                        gen_ms=gen_ms,
                        rtf=rtf,
                        duration_sec=duration,
                        sample_rate=sr,
                        channels=ch,
                        passed=passed,
                        error=err,
                    )
                )
            except Exception as exc:
                results.append(
                    CaseResult(
                        index=idx,
                        slug=slug,
                        label=label,
                        ttfa_ms=0.0,
                        gen_ms=0.0,
                        rtf=999.0,
                        duration_sec=0.0,
                        sample_rate=0,
                        channels=0,
                        passed=False,
                        error=str(exc),
                    )
                )

    return results


def print_summary_table(
    results: list[CaseResult],
    rtf_threshold: float,
    ttfa_threshold_ms: float,
    output_dir: Path,
) -> bool:
    """Print formatted results table and return True if all cases passed."""
    header = (
        f"{'#':>2} | {'Test Case':<24} | {'TTFA_ms':>8} | "
        f"{'Gen_ms':>8} | {'Duration':>8} | {'RTF':>6} | {'Result':<6}"
    )
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)

    passed_count = 0
    valid_results = [r for r in results if r.duration_sec > 0]

    for r in results:
        status = "PASS" if r.passed else "FAIL"
        if r.passed:
            passed_count += 1
        print(
            f"{r.index:>2} | {r.label:<24} | {r.ttfa_ms:>8.1f} | "
            f"{r.gen_ms:>8.1f} | {r.duration_sec:>7.2f}s | {r.rtf:>6.3f} | {status:<6}"
        )
        if r.error:
            print(f"     -> Note: {r.error}")

    print(sep)
    avg_rtf = (
        sum(r.rtf for r in valid_results) / len(valid_results) if valid_results else 0.0
    )
    avg_ttfa = (
        sum(r.ttfa_ms for r in valid_results) / len(valid_results)
        if valid_results
        else 0.0
    )
    print(
        f"Summary: {passed_count}/{len(results)} PASS | "
        f"Avg RTF={avg_rtf:.3f} (target < {rtf_threshold}) | "
        f"Avg TTFA={avg_ttfa:.1f}ms (target < {ttfa_threshold_ms:.0f}ms)"
    )
    print(f"WAV files saved to: {output_dir.resolve()}")
    return passed_count == len(results)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 10 challenging Vietnamese TTS test cases against voice/tts_service.py"
    )
    parser.add_argument(
        "--url",
        default=os.getenv("TTS_SERVER_URL", "http://127.0.0.1:8001"),
        help="Base URL of the TTS FastAPI service (default: http://127.0.0.1:8001)",
    )
    parser.add_argument(
        "--voice",
        default=os.getenv("VOICE_NAME", "user_clone"),
        help="Voice ID registered on TTS service (default: user_clone)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/voice_tests",
        help="Directory to save generated 16kHz WAV files",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default=os.getenv("TTS_DEVICE", "cpu").lower(),
        help="Target device for RTF threshold: cpu (<0.6) or gpu (<0.25)",
    )
    parser.add_argument(
        "--max-ttfa-ms",
        type=float,
        default=800.0,
        help="Maximum acceptable TTFA in milliseconds (default: 800.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds (default: 60.0)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    rtf_threshold = 0.25 if args.device == "gpu" else 0.6
    output_dir = Path(args.output_dir)

    results = run_voice_tests(
        base_url=args.url,
        voice=args.voice,
        output_dir=output_dir,
        rtf_threshold=rtf_threshold,
        ttfa_threshold_ms=args.max_ttfa_ms,
        timeout=args.timeout,
    )
    all_passed = print_summary_table(
        results=results,
        rtf_threshold=rtf_threshold,
        ttfa_threshold_ms=args.max_ttfa_ms,
        output_dir=output_dir,
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
