#!/usr/bin/env python3
"""Preprocess raw host livestream video for MuseTalk 1.5 + LiveTalking.

Pipeline (Phase 3 / Khâu 3.1.2):
1. Optionally short-circuit when ``--run_genavatar`` and ``--skip_if_exists`` are
   set and ``<livetalking_dir>/data/avatars/<avatar_id>/`` already has ``coords.pkl``
   and a non-empty ``full_imgs/`` directory.
2. Run FFmpeg to normalize the raw video to exact 25 FPS CFR, scale height to
   <= ``--max_height`` (default 720p, lanczos), strip all audio tracks (``-an``),
   and encode H.264 (``libx264``, ``yuv420p``, ``-crf 18``, ``-movflags +faststart``).
3. Probe the normalized video via ``ffprobe`` and validate exact FPS, max height,
   zero audio streams, positive duration, and emit a warning if duration exceeds
   ``--max_sec`` (default 60.0s to protect Colab Free 12.7 GB System RAM).
4. Optionally locate and run LiveTalking's ``genavatar_musetalk.py`` and verify
   ``<livetalking_dir>/data/avatars/<avatar_id>/`` contains ``coords.pkl`` and
   non-empty ``full_imgs/`` (reporting ``mask_coords_list.pkl`` if present).
5. Print a JSON report (``status: "OK" | "ERROR"``) to stdout.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


class VideoPreprocessError(RuntimeError):
    """Raised when video preprocessing, probing, validation, or avatar generation fails."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize host reference video to 25 FPS CFR (<= 720p, no audio) "
            "and optionally run LiveTalking genavatar_musetalk.py."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw input video file (e.g. data/avatar_ref/raw_host.mp4).",
    )
    parser.add_argument(
        "--output",
        default="data/avatar_ref/processed_host_25fps.mp4",
        help=(
            "Path to normalized 25 FPS MP4 output "
            "(default: data/avatar_ref/processed_host_25fps.mp4)."
        ),
    )
    parser.add_argument(
        "--avatar_id",
        default="host_vn_01",
        help="Avatar ID for LiveTalking cache directory (default: host_vn_01).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=25,
        help="Target constant frame rate in FPS (default: 25).",
    )
    parser.add_argument(
        "--max_height",
        type=int,
        default=720,
        help="Maximum output video height in pixels (default: 720).",
    )
    parser.add_argument(
        "--max_sec",
        type=float,
        default=60.0,
        help="Recommended maximum duration in seconds before warning (default: 60.0).",
    )
    parser.add_argument(
        "--bbox_shift",
        type=int,
        default=0,
        help="Face bounding-box vertical shift passed to genavatar_musetalk.py (default: 0).",
    )
    parser.add_argument(
        "--livetalking_dir",
        default="/content/LiveTalking",
        help="Path to cloned LiveTalking repository (default: /content/LiveTalking).",
    )
    parser.add_argument(
        "--run_genavatar",
        action="store_true",
        help="Run genavatar_musetalk.py after FFmpeg normalization to build avatar cache.",
    )
    parser.add_argument(
        "--skip_if_exists",
        action="store_true",
        help=(
            "When --run_genavatar is set, skip preprocessing/regeneration if "
            "<livetalking_dir>/data/avatars/<avatar_id>/coords.pkl and non-empty "
            "full_imgs/ already exist."
        ),
    )
    parser.add_argument(
        "--loop-mode",
        choices=("none", "boomerang"),
        default="none",
        help="Optional loop smoothing mode for base avatar video: 'none' or 'boomerang' (default: none).",
    )
    return parser.parse_args(argv)


def _run_subprocess(
    cmd: list[str],
    step_name: str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise VideoPreprocessError(f"{step_name} failed to execute: {exc}") from exc

    if result.returncode != 0:
        err_detail = (result.stderr or result.stdout or "").strip()
        raise VideoPreprocessError(
            f"{step_name} failed (exit {result.returncode}): {err_detail}"
        )
    return result


def _parse_rate(rate_str: str) -> float:
    if not rate_str or rate_str in {"0/0", "N/A"}:
        return 0.0
    try:
        return float(Fraction(rate_str))
    except (ValueError, ZeroDivisionError):
        return 0.0


def inspect_avatar_cache(livetalking_dir: Path, avatar_id: str) -> dict[str, Any]:
    """Inspect LiveTalking avatar cache directory for coords.pkl and full_imgs/."""
    avatar_dir = Path(livetalking_dir) / "data" / "avatars" / avatar_id
    full_imgs_dir = avatar_dir / "full_imgs"
    coords_pkl = avatar_dir / "coords.pkl"
    mask_coords_pkl = avatar_dir / "mask_coords_list.pkl"

    full_imgs_count = 0
    if full_imgs_dir.is_dir():
        full_imgs_count = sum(1 for item in full_imgs_dir.iterdir() if item.is_file())

    has_coords_pkl = coords_pkl.is_file()
    has_mask_coords_list_pkl = mask_coords_pkl.is_file()
    exists = has_coords_pkl and full_imgs_count > 0

    return {
        "exists": exists,
        "avatar_dir": str(avatar_dir),
        "full_imgs_count": full_imgs_count,
        "has_coords_pkl": has_coords_pkl,
        "has_mask_coords_list_pkl": has_mask_coords_list_pkl,
    }


def run_ffmpeg_normalize(
    input_path: Path,
    output_path: Path,
    *,
    fps: int = 25,
    max_height: int = 720,
    loop_mode: str = "none",
) -> None:
    """Normalize input video to exact CFR FPS, <= max_height, no audio, H.264 yuv420p."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise VideoPreprocessError(
            "ffmpeg not found in PATH. Install it first (e.g. `brew install ffmpeg`)."
        )
    if loop_mode not in ("none", "boomerang"):
        raise VideoPreprocessError(
            f"Unsupported --loop-mode '{loop_mode}' (expected 'none' or 'boomerang')."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    vf_filter = f"fps={fps},scale=-2:'min({max_height},ih)':flags=lanczos"

    def _build_cmd(cfr_flag: str) -> list[str]:
        filter_args = (
            [
                "-filter_complex",
                f"[0:v]{vf_filter},split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[v]",
                "-map",
                "[v]",
            ]
            if loop_mode == "boomerang"
            else ["-vf", vf_filter]
        )
        return [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            *filter_args,
            cfr_flag,
            "cfr",
            "-r",
            str(fps),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    try:
        _run_subprocess(_build_cmd("-vsync"), "FFmpeg video normalization")
    except VideoPreprocessError as exc:
        if "vsync" in str(exc).lower() and "unrecognized option" in str(exc).lower():
            _run_subprocess(_build_cmd("-fps_mode"), "FFmpeg video normalization")
        else:
            raise


def probe_video(path: Path) -> dict[str, Any]:
    """Probe a video file with ffprobe and return normalized metadata."""
    video_path = Path(path)
    if not video_path.is_file():
        raise VideoPreprocessError(f"Video file not found for ffprobe: {video_path}")

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise VideoPreprocessError(
            "ffprobe not found in PATH. Install ffmpeg/ffprobe first."
        )

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    result = _run_subprocess(cmd, "ffprobe video inspection")

    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise VideoPreprocessError(f"Failed to parse ffprobe JSON output: {exc}") from exc

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise VideoPreprocessError(f"No video stream found in {video_path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    r_frame_rate = str(video_stream.get("r_frame_rate") or "")
    avg_frame_rate = str(video_stream.get("avg_frame_rate") or "")
    fps = round(_parse_rate(r_frame_rate), 4)
    avg_fps = round(_parse_rate(avg_frame_rate), 4)

    raw_duration = video_stream.get("duration") or fmt.get("duration") or 0.0
    try:
        duration_sec = round(float(raw_duration), 3)
    except (TypeError, ValueError):
        duration_sec = 0.0

    raw_nb_frames = video_stream.get("nb_frames")
    nb_frames: int | None
    try:
        nb_frames = int(raw_nb_frames) if raw_nb_frames is not None else None
    except (TypeError, ValueError):
        nb_frames = None

    raw_size = fmt.get("size")
    try:
        size_bytes = int(raw_size) if raw_size is not None else video_path.stat().st_size
    except (TypeError, ValueError, OSError):
        size_bytes = 0

    return {
        "path": str(video_path),
        "codec_name": str(video_stream.get("codec_name") or ""),
        "pix_fmt": str(video_stream.get("pix_fmt") or ""),
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "r_frame_rate": r_frame_rate,
        "avg_frame_rate": avg_frame_rate,
        "fps": fps,
        "avg_fps": avg_fps,
        "has_audio": has_audio,
        "duration_sec": duration_sec,
        "nb_frames": nb_frames,
        "size_bytes": size_bytes,
    }


def validate_processed_video(
    meta: dict[str, Any],
    expected_fps: int = 25,
    max_height: int = 720,
    max_sec: float = 60.0,
) -> list[str]:
    """Validate normalized video metadata; return warnings and raise on hard failures."""
    warnings: list[str] = []

    r_frame_rate = str(meta.get("r_frame_rate") or "")
    parsed_r_fps = _parse_rate(r_frame_rate) if r_frame_rate else float(meta.get("fps") or 0.0)
    expected_rate_str = f"{expected_fps}/1"
    if r_frame_rate != expected_rate_str and abs(parsed_r_fps - float(expected_fps)) > 1e-3:
        raise VideoPreprocessError(
            f"Expected exact {expected_fps} FPS ({expected_rate_str}), "
            f"got r_frame_rate={r_frame_rate!r} (fps={parsed_r_fps})."
        )

    height = int(meta.get("height") or 0)
    if height <= 0 or height > max_height:
        raise VideoPreprocessError(
            f"Invalid video height {height}px (must be between 1 and {max_height}px)."
        )

    if bool(meta.get("has_audio")):
        raise VideoPreprocessError(
            "Processed video still contains an audio stream (expected -an / no audio)."
        )

    duration_sec = float(meta.get("duration_sec") or 0.0)
    if duration_sec <= 0.0:
        raise VideoPreprocessError(
            f"Processed video duration must be positive (got {duration_sec}s)."
        )

    if duration_sec > max_sec:
        warnings.append(
            f"Video duration ({duration_sec:.2f}s) exceeds recommended max_sec "
            f"({max_sec:.1f}s); long clips may exceed 12.7 GB System RAM on Colab Free."
        )

    return warnings


def find_genavatar_script(livetalking_dir: Path) -> Path:
    """Locate MuseTalk genavatar script inside LiveTalking."""
    root = Path(livetalking_dir)
    if not root.is_dir():
        raise VideoPreprocessError(
            f"LiveTalking directory not found: {root}"
        )

    direct_candidates = [
        root / "genavatar_musetalk.py",
        root / "musetalk" / "genavatar_musetalk.py",
        root / "avatars" / "musetalk" / "genavatar.py",
    ]
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    recursive_matches = sorted(p for p in root.rglob("genavatar_musetalk.py") if p.is_file())
    if recursive_matches:
        return recursive_matches[0]

    recursive_musetalk_genavatar = sorted(
        p
        for p in root.rglob("genavatar.py")
        if p.is_file() and "musetalk" in p.parent.name.lower()
    )
    if recursive_musetalk_genavatar:
        return recursive_musetalk_genavatar[0]

    raise VideoPreprocessError(
        f"genavatar_musetalk.py / avatars/musetalk/genavatar.py not found under {root} "
        "(checked root, musetalk/, avatars/musetalk/, and recursive search)."
    )


def _build_livetalking_env(livetalking_dir: Path) -> dict[str, str]:
    """Build subprocess env with livetalking_dir prepended to PYTHONPATH."""
    env = os.environ.copy()
    lt_path = str(livetalking_dir)
    existing_pythonpath = env.get("PYTHONPATH", "")
    if existing_pythonpath:
        parts = existing_pythonpath.split(os.pathsep)
        if lt_path not in parts:
            env["PYTHONPATH"] = os.pathsep.join([lt_path, existing_pythonpath])
    else:
        env["PYTHONPATH"] = lt_path
    return env


def _detect_genavatar_flags(
    script_path: Path,
    livetalking_dir: Path,
    *,
    env: dict[str, str] | None = None,
) -> set[str] | None:
    """Inspect --help output of genavatar script to see supported optional flags."""
    try:
        probe = subprocess.run(
            [sys.executable, str(script_path), "--help"],
            cwd=str(livetalking_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except OSError:
        return None

    help_text = f"{probe.stdout or ''}\n{probe.stderr or ''}"
    if probe.returncode != 0 or not help_text.strip():
        return None

    supported: set[str] = set()
    for flag in (
        "--file",
        "--video_path",
        "--avatar_id",
        "--save_path",
        "--version",
        "--bbox_shift",
    ):
        if flag in help_text:
            supported.add(flag)
    return supported or None


def _is_modern_genavatar(script_path: Path, supported_flags: set[str] | None) -> bool:
    """Determine whether genavatar script uses modern `--file` flags or legacy `--video_path`."""
    if supported_flags is not None:
        if "--file" in supported_flags and "--video_path" not in supported_flags:
            return True
        if "--video_path" in supported_flags:
            return False
    return script_path.name == "genavatar.py"


def run_genavatar(
    video_path: Path,
    *,
    avatar_id: str,
    livetalking_dir: Path,
    bbox_shift: int = 0,
) -> dict[str, Any]:
    """Run LiveTalking's MuseTalk genavatar script and verify generated avatar cache."""
    lt_dir = Path(livetalking_dir)
    script_path = find_genavatar_script(lt_dir)
    resolved_video = Path(video_path).resolve()
    if not resolved_video.is_file():
        raise VideoPreprocessError(
            f"Processed video not found for genavatar: {resolved_video}"
        )

    env = _build_livetalking_env(lt_dir)
    supported_flags = _detect_genavatar_flags(script_path, lt_dir, env=env)
    modern = _is_modern_genavatar(script_path, supported_flags)

    if modern:
        save_path = lt_dir / "data" / "avatars"
        cmd = [
            sys.executable,
            str(script_path),
            "--file",
            str(resolved_video),
            "--avatar_id",
            avatar_id,
        ]
        if supported_flags is None or "--save_path" in supported_flags:
            cmd.extend(["--save_path", str(save_path)])
        if supported_flags is None or "--version" in supported_flags:
            cmd.extend(["--version", "v15"])
        if supported_flags is None or "--bbox_shift" in supported_flags:
            cmd.extend(["--bbox_shift", str(bbox_shift)])
    else:
        cmd = [
            sys.executable,
            str(script_path),
            "--video_path",
            str(resolved_video),
            "--avatar_id",
            avatar_id,
        ]
        if supported_flags is None or "--bbox_shift" in supported_flags:
            cmd.extend(["--bbox_shift", str(bbox_shift)])

    _run_subprocess(cmd, f"LiveTalking {script_path.name}", cwd=lt_dir, env=env)

    cache_info = inspect_avatar_cache(lt_dir, avatar_id)
    if not cache_info["exists"]:
        raise VideoPreprocessError(
            f"Avatar cache verification failed at {cache_info['avatar_dir']}: "
            f"has_coords_pkl={cache_info['has_coords_pkl']}, "
            f"full_imgs_count={cache_info['full_imgs_count']}."
        )

    return {
        "script_path": str(script_path),
        "avatar_dir": cache_info["avatar_dir"],
        "full_imgs_count": cache_info["full_imgs_count"],
        "has_coords_pkl": cache_info["has_coords_pkl"],
        "has_mask_coords_list_pkl": cache_info["has_mask_coords_list_pkl"],
    }


def preprocess_video(
    input_path: Path,
    output_path: Path,
    *,
    avatar_id: str = "host_vn_01",
    fps: int = 25,
    max_height: int = 720,
    max_sec: float = 60.0,
    bbox_shift: int = 0,
    livetalking_dir: Path = Path("/content/LiveTalking"),
    run_genavatar_flag: bool = False,
    skip_if_exists: bool = False,
    loop_mode: str = "none",
) -> dict[str, Any]:
    """Execute video normalization, ffprobe validation, and optional avatar cache generation."""
    if fps <= 0:
        raise VideoPreprocessError(f"--fps must be positive (got {fps}).")
    if max_height <= 0:
        raise VideoPreprocessError(f"--max_height must be positive (got {max_height}).")
    if max_sec <= 0:
        raise VideoPreprocessError(f"--max_sec must be positive (got {max_sec}).")
    if not avatar_id.strip():
        raise VideoPreprocessError("--avatar_id must not be empty.")

    if run_genavatar_flag and skip_if_exists:
        cache_info = inspect_avatar_cache(livetalking_dir, avatar_id)
        if cache_info["exists"]:
            return {
                "status": "OK",
                "cached": True,
                "avatar_id": avatar_id,
                "output_path": str(output_path),
                "avatar_dir": cache_info["avatar_dir"],
                "full_imgs_count": cache_info["full_imgs_count"],
                "has_coords_pkl": cache_info["has_coords_pkl"],
                "has_mask_coords_list_pkl": cache_info["has_mask_coords_list_pkl"],
                "warnings": [],
            }

    if not input_path.is_file():
        raise VideoPreprocessError(f"Input video file not found: {input_path}")

    if input_path.resolve() == output_path.resolve():
        raise VideoPreprocessError(
            "Input and output video paths must be different to avoid overwriting source."
        )

    run_ffmpeg_normalize(
        input_path,
        output_path,
        fps=fps,
        max_height=max_height,
        loop_mode=loop_mode,
    )

    meta = probe_video(output_path)
    warnings = validate_processed_video(
        meta,
        expected_fps=fps,
        max_height=max_height,
        max_sec=max_sec,
    )

    report: dict[str, Any] = {
        "status": "OK",
        "cached": False,
        "avatar_id": avatar_id,
        "output_path": str(output_path),
        "video": meta,
        "warnings": warnings,
    }

    if run_genavatar_flag:
        genavatar_info = run_genavatar(
            output_path,
            avatar_id=avatar_id,
            livetalking_dir=livetalking_dir,
            bbox_shift=bbox_shift,
        )
        report["genavatar"] = genavatar_info

    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = preprocess_video(
            input_path=Path(args.input),
            output_path=Path(args.output),
            avatar_id=args.avatar_id,
            fps=args.fps,
            max_height=args.max_height,
            max_sec=args.max_sec,
            bbox_shift=args.bbox_shift,
            livetalking_dir=Path(args.livetalking_dir),
            run_genavatar_flag=args.run_genavatar,
            skip_if_exists=args.skip_if_exists,
            loop_mode=args.loop_mode,
        )
        print(json.dumps(report, ensure_ascii=False))
        return 0
    except VideoPreprocessError as exc:
        err_report: dict[str, Any] = {
            "status": "ERROR",
            "error": str(exc),
            "avatar_id": args.avatar_id,
        }
        print(json.dumps(err_report, ensure_ascii=False))
        return 1
    except Exception as exc:  # pragma: no cover
        err_report = {
            "status": "ERROR",
            "error": f"Unexpected error: {exc}",
            "avatar_id": args.avatar_id,
        }
        print(json.dumps(err_report, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
