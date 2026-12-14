#!/usr/bin/env python3
"""Prepare idempotent demo assets for Google Colab AI Livestream MVP testing.

Ensures both demo inputs exist locally (and syncs them to Google Drive cache
when Drive is mounted):
  1. `data/avatar_ref/raw_host.mp4`: downloads MuseTalk's official MIT sample
     video (`yongen.mp4`, fallback `sun.mp4`) if missing.
  2. `data/voice_ref/ref_clean.wav`: synthesizes a clean 6-second 48kHz Mono
     16-bit PCM Vietnamese speech sample via `espeak-ng -v vi` + `ffmpeg`
     (`highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11`, `-ac 1 -ar 48000`) from
     `data/voice_ref/ref_transcript.txt` if missing.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

MUSETALK_SAMPLE_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/TMElyralab/MuseTalk/main/data/video/yongen.mp4",
    "https://raw.githubusercontent.com/TMElyralab/MuseTalk/main/data/video/sun.mp4",
)

DEFAULT_VN_TRANSCRIPT = (
    "Xin chào mọi người đang xem buổi phát trực tiếp hôm nay, "
    "mình sẽ chia sẻ những thông tin hữu ích và giải đáp ngay mọi thắc mắc của các bạn nhé."
)


class DemoAssetError(RuntimeError):
    """Raised when demo asset preparation fails."""


def _is_non_empty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _copy_if_drive_mounted(local_path: Path, drive_dest: Path, drive_cache_root: Path) -> bool:
    """Copy a local asset into the Drive cache if Drive is mounted."""
    if not drive_cache_root.parent.is_dir():
        return False
    if local_path.resolve() == drive_dest.resolve():
        return True
    drive_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = drive_dest.with_suffix(drive_dest.suffix + ".tmp")
    shutil.copy2(local_path, tmp_dest)
    os.replace(tmp_dest, drive_dest)
    return True


def _download_file(url: str, dest: Path, timeout_sec: float = 60.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ai-livestream-mvp/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if getattr(resp, "status", 200) >= 400:
                raise DemoAssetError(f"HTTP {resp.status} downloading {url}")
            with tmp_path.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
        if not _is_non_empty_file(tmp_path):
            raise DemoAssetError(f"Downloaded empty file from {url}")
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def ensure_raw_host_video(
    raw_host_path: Path,
    drive_cache_root: Path,
    *,
    urls: Sequence[str] = MUSETALK_SAMPLE_URLS,
    force: bool = False,
) -> tuple[str, bool]:
    """Ensure `raw_host.mp4` exists locally; return `(source, drive_synced)`."""
    drive_avatar_path = drive_cache_root / "avatar_ref" / raw_host_path.name

    if not force and _is_non_empty_file(raw_host_path):
        synced = _copy_if_drive_mounted(raw_host_path, drive_avatar_path, drive_cache_root)
        return "existing", synced

    if not force and _is_non_empty_file(drive_avatar_path):
        raw_host_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(drive_avatar_path, raw_host_path)
        return f"drive_cache:{drive_avatar_path}", True

    errors: list[str] = []
    for url in urls:
        try:
            _download_file(url, raw_host_path)
            synced = _copy_if_drive_mounted(raw_host_path, drive_avatar_path, drive_cache_root)
            return url, synced
        except (urllib.error.URLError, OSError, DemoAssetError) as exc:
            errors.append(f"{url} -> {exc}")

    raise DemoAssetError(
        "Failed to download MuseTalk sample video from all URLs:\n  - " + "\n  - ".join(errors)
    )


def ensure_ref_clean_wav(
    ref_clean_path: Path,
    transcript_path: Path,
    drive_cache_root: Path,
    *,
    target_sec: float = 6.0,
    force: bool = False,
) -> tuple[str, bool]:
    """Ensure 6s 48kHz Mono 16-bit PCM Vietnamese `ref_clean.wav` exists."""
    drive_voice_path = drive_cache_root / "voice_ref" / ref_clean_path.name

    if not force and _is_non_empty_file(ref_clean_path):
        synced = _copy_if_drive_mounted(ref_clean_path, drive_voice_path, drive_cache_root)
        return "existing", synced

    if not force and _is_non_empty_file(drive_voice_path):
        ref_clean_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(drive_voice_path, ref_clean_path)
        return f"drive_cache:{drive_voice_path}", True

    espeak_bin = shutil.which("espeak-ng")
    if not espeak_bin:
        raise DemoAssetError("`espeak-ng` binary not found in PATH. Install via apt-get/brew.")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise DemoAssetError("`ffmpeg` binary not found in PATH. Install via apt-get/brew.")

    text = DEFAULT_VN_TRANSCRIPT
    if transcript_path.is_file():
        loaded = transcript_path.read_text(encoding="utf-8").strip()
        if loaded:
            text = loaded

    ref_clean_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="demo_voice_") as tmp_dir:
        tmp_raw = Path(tmp_dir) / "espeak_raw.wav"
        tmp_clean = Path(tmp_dir) / "ref_clean.wav"

        espeak_cmd = [espeak_bin, "-v", "vi", "-w", str(tmp_raw), text]
        espeak_res = subprocess.run(espeak_cmd, capture_output=True, text=True)
        if espeak_res.returncode != 0 or not _is_non_empty_file(tmp_raw):
            raise DemoAssetError(
                f"espeak-ng failed (exit {espeak_res.returncode}): {espeak_res.stderr.strip()}"
            )

        dur_str = f"{max(target_sec, 1.0):.2f}"
        af_chain = f"highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11,apad=whole_dur={dur_str}"
        ffmpeg_cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(tmp_raw),
            "-af",
            af_chain,
            "-t",
            dur_str,
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(tmp_clean),
        ]
        ffmpeg_res = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if ffmpeg_res.returncode != 0 or not _is_non_empty_file(tmp_clean):
            raise DemoAssetError(
                f"ffmpeg conversion failed (exit {ffmpeg_res.returncode}): {ffmpeg_res.stderr.strip()}"
            )

        tmp_dest = ref_clean_path.with_suffix(ref_clean_path.suffix + ".tmp")
        shutil.copy2(tmp_clean, tmp_dest)
        os.replace(tmp_dest, ref_clean_path)

    synced = _copy_if_drive_mounted(ref_clean_path, drive_voice_path, drive_cache_root)
    return "espeak-ng+ffmpeg", synced


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare idempotent demo avatar video and Vietnamese reference voice WAV."
    )
    parser.add_argument(
        "--raw-host",
        default="data/avatar_ref/raw_host.mp4",
        help="Path to raw host avatar video (default: data/avatar_ref/raw_host.mp4)",
    )
    parser.add_argument(
        "--ref-clean",
        default="data/voice_ref/ref_clean.wav",
        help="Path to clean 48kHz Mono 16-bit PCM voice ref WAV (default: data/voice_ref/ref_clean.wav)",
    )
    parser.add_argument(
        "--transcript",
        default="data/voice_ref/ref_transcript.txt",
        help="Path to Vietnamese transcript file (default: data/voice_ref/ref_transcript.txt)",
    )
    parser.add_argument(
        "--drive-cache",
        default="/content/drive/MyDrive/ai-livestream-cache",
        help="Google Drive cache root directory (synced only if Drive is mounted)",
    )
    parser.add_argument(
        "--target-sec",
        type=float,
        default=6.0,
        help="Target duration in seconds for generated demo voice WAV (default: 6.0)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download/re-generation even if local files already exist",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    raw_host_path = Path(args.raw_host)
    ref_clean_path = Path(args.ref_clean)
    transcript_path = Path(args.transcript)
    drive_cache_root = Path(args.drive_cache)

    try:
        raw_host_source, raw_host_synced = ensure_raw_host_video(
            raw_host_path,
            drive_cache_root,
            force=args.force,
        )
        ref_clean_source, ref_clean_synced = ensure_ref_clean_wav(
            ref_clean_path,
            transcript_path,
            drive_cache_root,
            target_sec=args.target_sec,
            force=args.force,
        )
    except DemoAssetError as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    summary = {
        "status": "OK",
        "raw_host_path": str(raw_host_path),
        "ref_clean_path": str(ref_clean_path),
        "sources": {
            "raw_host": raw_host_source,
            "ref_clean": ref_clean_source,
        },
        "drive_synced": {
            "raw_host": raw_host_synced,
            "ref_clean": ref_clean_synced,
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
