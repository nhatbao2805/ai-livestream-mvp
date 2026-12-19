#!/usr/bin/env python3
"""Slice a source video into normalized 25fps CFR gesture clips + LiveTalking custom_config.json."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

DEFAULT_CLIP_SPECS: list[tuple[str, int]] = [
    ("idle_1", 1),
    ("idle_2", 11),
    ("idle_3", 12),
    ("greet", 2),
    ("excited", 3),
    ("point_product", 4),
    ("hold_product", 5),
]


def build_clip_specs(count: int) -> list[tuple[str, int]]:
    specs = list(DEFAULT_CLIP_SPECS[:count])
    extra_idx = 4
    while len(specs) < count:
        specs.append((f"idle_{extra_idx}", 10 + extra_idx))
        extra_idx += 1
    return specs


def _probe_duration(input_path: Path) -> float:
    """Probe input video duration in seconds via ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError(
            "ffprobe is not installed or not on PATH. Install ffmpeg/ffprobe and retry."
        )
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(input_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {input_path} (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    try:
        duration = float((proc.stdout or "").strip())
    except ValueError as exc:
        raise RuntimeError(f"Could not parse duration from ffprobe output: {proc.stdout!r}") from exc
    if duration <= 0.0:
        raise RuntimeError(f"Input video duration must be positive (got {duration}s).")
    return duration


def prepare_clips(
    input_path: Path,
    out_dir: Path,
    clip_sec: float = 8.0,
    count: int = 7,
    fps: int = 25,
    loop_mode: str = "boomerang",
    max_height: int = 720,
) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH. Install ffmpeg (e.g. `brew install ffmpeg`) and retry."
        )
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if loop_mode not in ("boomerang", "hard"):
        raise ValueError(f"Unsupported loop_mode '{loop_mode}' (expected 'boomerang' or 'hard').")

    duration = _probe_duration(input_path)
    eff_clip_sec = min(clip_sec, max(2.0, duration * 0.55), duration)
    max_start = max(0.0, duration - eff_clip_sec)

    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_clip_specs(count)
    custom_entries: list[dict[str, object]] = []

    base_vf = f"fps={fps},scale=-2:'min({max_height},ih)':flags=lanczos"

    for idx, (name, audiotype) in enumerate(specs):
        start_sec = (max_start * idx / (len(specs) - 1)) if len(specs) > 1 else 0.0
        out_file = out_dir / f"{name}.mp4"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{start_sec:.2f}",
            "-i",
            str(input_path),
            "-t",
            f"{eff_clip_sec:.2f}",
        ]
        if loop_mode == "boomerang":
            cmd.extend(
                [
                    "-filter_complex",
                    f"[0:v]{base_vf},split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[v]",
                    "-map",
                    "[v]",
                ]
            )
        else:
            cmd.extend(["-vf", base_vf])

        cmd.extend(
            [
                "-r",
                str(fps),
                "-fps_mode",
                "cfr",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(out_file),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed for {out_file.name} (exit {proc.returncode}): {proc.stderr.strip()}"
            )

        # Extract JPEG frames into <out_dir>/<name>_imgs/%08d.jpg for LiveTalking load_custom_video()
        img_dir = out_dir / f"{name}_imgs"
        if img_dir.exists():
            shutil.rmtree(img_dir)
        img_dir.mkdir(parents=True, exist_ok=True)
        extract_cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(out_file),
            "-q:v",
            "2",
            str(img_dir / "%08d.jpg"),
        ]
        extract_proc = subprocess.run(extract_cmd, capture_output=True, text=True)
        if extract_proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg frame extraction failed for {out_file.name} (exit {extract_proc.returncode}): {extract_proc.stderr.strip()}"
            )

        # Generate matching silent 16kHz mono PCM16 WAV for LiveTalking audiopath
        frame_count = sum(1 for p in img_dir.iterdir() if p.suffix.lower() == ".jpg")
        if frame_count <= 0:
            raise RuntimeError(
                f"Extracted 0 JPEG frames for {out_file.name} (start={start_sec:.2f}s, t={eff_clip_sec:.2f}s, input duration={duration:.2f}s)."
            )
        actual_duration = frame_count / float(fps)
        wav_path = out_dir / f"{name}.wav"
        sample_rate = 16000
        num_samples = max(1, int(round(actual_duration * sample_rate)))
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * num_samples)

        custom_entries.append(
            {
                "audiotype": audiotype,
                "name": name,
                "imgpath": str(img_dir.resolve()),
                "audiopath": str(wav_path.resolve()),
                "fps": fps,
            }
        )

    config_path = out_dir / "custom_config.json"
    config_path.write_text(
        json.dumps(custom_entries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return config_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Slice a test/stock video into 25fps CFR gesture clips and custom_config.json for LiveTalking."
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to source video.mp4")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for clips and config")
    parser.add_argument("--clip-sec", type=float, default=8.0, help="Duration of each clip in seconds (default: 8)")
    parser.add_argument("--count", type=int, default=7, help="Number of clips to generate (default: 7, includes idle_3=12)")
    parser.add_argument("--fps", type=int, default=25, help="Target CFR frame rate (default: 25)")
    parser.add_argument(
        "--loop-mode",
        choices=("boomerang", "hard"),
        default="boomerang",
        help="Loop smoothing mode: 'boomerang' (ping-pong seamless) or 'hard' (default: boomerang)",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=720,
        help="Maximum output video height in pixels (default: 720)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config_path = prepare_clips(
            input_path=args.input,
            out_dir=args.out_dir,
            clip_sec=args.clip_sec,
            count=args.count,
            fps=args.fps,
            loop_mode=args.loop_mode,
            max_height=args.max_height,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Prepared {args.count} clips and wrote {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
