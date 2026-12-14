#!/usr/bin/env python3
"""Preprocess raw voice reference audio for VieNeu-TTS voice cloning.

Pipeline (Phase 1 / Khâu 1.1.2):
1. Run FFmpeg to filter low-frequency rumble (< 80 Hz), force Mono 16-bit PCM,
   and normalize loudness to ``--target-lufs`` (default -18.0 LUFS) at ``--sr``
   (default 48000 Hz), plus a 16 kHz Mono copy for Silero VAD inside a
   temporary directory.
2. Run Silero VAD (``silero_vad.load_silero_vad`` + ``get_speech_timestamps``)
   on the 16 kHz audio and map speech timestamps back to the target sample rate
   with safe padding (``--pad-ms``) to trim leading/trailing silence without
   clipping start/end syllables or losing 48 kHz fidelity.
3. Validate duration: fail with non-zero exit and JSON ``"status": "ERROR"`` if
   no speech is detected or duration < ``--min-sec`` (default 3.0s). If longer
   than ``--max-sec`` (default 8.5s), soft-trim at the nearest speech segment
   end <= ``--max-sec`` (or apply a short fade-out at ``--max-sec`` if a single
   continuous segment exceeds ``--max-sec``).
4. Write Mono 16-bit PCM WAV to ``--output`` and print a JSON report to stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

VAD_SAMPLE_RATE = 16000
DEFAULT_FADE_OUT_MS = 50.0


class AudioPreprocessError(RuntimeError):
    """Raised when audio preprocessing fails validation or a pipeline step."""

    def __init__(self, message: str, *, duration_sec: float | None = None) -> None:
        super().__init__(message)
        self.duration_sec = duration_sec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess raw reference voice audio: FFmpeg highpass/loudnorm + "
            "Silero VAD silence trim + duration validation."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw input audio file (e.g. data/voice_ref/raw_sample.m4a).",
    )
    parser.add_argument(
        "--output",
        default="data/voice_ref/ref_clean.wav",
        help="Path to output Mono 16-bit PCM WAV (default: data/voice_ref/ref_clean.wav).",
    )
    parser.add_argument(
        "--sr",
        type=int,
        default=48000,
        help="Target output sample rate in Hz (default: 48000).",
    )
    parser.add_argument(
        "--target-lufs",
        type=float,
        default=-18.0,
        help="Target integrated loudness in LUFS for FFmpeg loudnorm (default: -18.0).",
    )
    parser.add_argument(
        "--max-sec",
        type=float,
        default=8.5,
        help="Maximum allowed output duration in seconds (default: 8.5).",
    )
    parser.add_argument(
        "--min-sec",
        type=float,
        default=3.0,
        help="Minimum required speech duration in seconds (default: 3.0).",
    )
    parser.add_argument(
        "--pad-ms",
        type=float,
        default=150.0,
        help="Leading/trailing padding in milliseconds around detected speech (default: 150).",
    )
    return parser.parse_args(argv)


def _run_subprocess(cmd: list[str], step_name: str) -> None:
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise AudioPreprocessError(f"{step_name} failed to execute: {exc}") from exc

    if result.returncode != 0:
        err_detail = (result.stderr or result.stdout or "").strip()
        raise AudioPreprocessError(
            f"{step_name} failed (exit {result.returncode}): {err_detail}"
        )


def run_ffmpeg_preprocess(
    input_path: Path,
    full_wav_path: Path,
    vad_wav_path: Path,
    *,
    sr: int,
    target_lufs: float,
) -> None:
    """Filter <80Hz rumble, force Mono 16-bit PCM, normalize loudness, and create 16kHz VAD copy."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AudioPreprocessError(
            "ffmpeg not found in PATH. Install it first (e.g. `brew install ffmpeg`)."
        )

    audio_filter = f"highpass=f=80,loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
    cmd_full = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-af",
        audio_filter,
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-c:a",
        "pcm_s16le",
        str(full_wav_path),
    ]
    _run_subprocess(cmd_full, "FFmpeg loudness normalization")

    # Resample directly from the normalized full-rate WAV so timestamps stay 1:1 aligned.
    cmd_vad = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(full_wav_path),
        "-ac",
        "1",
        "-ar",
        str(VAD_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(vad_wav_path),
    ]
    _run_subprocess(cmd_vad, "FFmpeg 16kHz VAD resample")


def read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as a 1D float32 numpy array in [-1.0, 1.0]."""
    try:
        import soundfile as sf  # type: ignore

        data, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1, dtype=np.float32)
        return arr, int(file_sr)
    except ImportError:
        pass

    with wave.open(str(path), "rb") as wf:
        file_sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise AudioPreprocessError(
            f"Unsupported WAV sample width ({sampwidth} bytes) without soundfile installed."
        )
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return pcm, int(file_sr)


def write_wav_pcm16(path: Path, audio: np.ndarray, sr: int) -> None:
    """Write a 1D float32 array as Mono 16-bit PCM WAV, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)

    try:
        import soundfile as sf  # type: ignore

        sf.write(str(path), clipped, sr, subtype="PCM_16", format="WAV")
        return
    except ImportError:
        pass

    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())


def detect_speech_segments_16k(audio_16k: np.ndarray) -> list[dict[str, int]]:
    """Run Silero VAD on 16kHz Mono float32 audio and return sample-index segments."""
    try:
        import torch  # type: ignore
        from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore
    except ImportError as exc:
        raise AudioPreprocessError(
            f"Missing VAD dependency ({exc.name}). Install silero-vad and torch "
            "(e.g. from requirements-voice.txt or on Google Colab) to run Silero VAD."
        ) from exc

    model = load_silero_vad()
    wav_tensor = torch.from_numpy(np.ascontiguousarray(audio_16k, dtype=np.float32))
    timestamps = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=VAD_SAMPLE_RATE,
    )
    return [{"start": int(seg["start"]), "end": int(seg["end"])} for seg in timestamps]


def compute_trim_bounds(
    speech_timestamps_16k: list[dict[str, int]],
    *,
    total_samples: int,
    sr: int,
    min_sec: float,
    max_sec: float,
    pad_ms: float,
) -> tuple[int, int, bool, bool]:
    """Map 16kHz VAD timestamps to target sample rate and compute validated trim bounds.

    Returns:
        (trim_start, trim_end, soft_trimmed, fade_out_applied)
    """
    if total_samples <= 0:
        raise AudioPreprocessError("Normalized audio is empty.", duration_sec=0.0)

    if not speech_timestamps_16k:
        raise AudioPreprocessError("No speech detected in input audio.", duration_sec=0.0)

    scale = sr / float(VAD_SAMPLE_RATE)
    mapped_segments: list[tuple[int, int]] = []
    for seg in speech_timestamps_16k:
        start_sr = max(0, min(total_samples, round(seg["start"] * scale)))
        end_sr = max(0, min(total_samples, round(seg["end"] * scale)))
        if end_sr > start_sr:
            mapped_segments.append((start_sr, end_sr))

    if not mapped_segments:
        raise AudioPreprocessError(
            "No valid speech segments after mapping timestamps.", duration_sec=0.0
        )

    pad_samples = round(pad_ms * sr / 1000.0)
    min_samples = round(min_sec * sr)
    max_samples = round(max_sec * sr)

    trim_start = max(0, mapped_segments[0][0] - pad_samples)
    trim_end = min(total_samples, mapped_segments[-1][1] + pad_samples)

    soft_trimmed = False
    fade_out_applied = False

    if (trim_end - trim_start) > max_samples:
        soft_trimmed = True
        max_allowed_end = min(total_samples, trim_start + max_samples)

        # Pick the nearest speech segment end <= max_sec that still satisfies >= min_sec.
        best_seg_end: int | None = None
        for _, seg_end in mapped_segments:
            seg_len = seg_end - trim_start
            if min_samples <= seg_len <= max_samples:
                best_seg_end = seg_end

        if best_seg_end is not None:
            trim_end = min(max_allowed_end, best_seg_end + pad_samples)
            fade_out_applied = False
        else:
            trim_end = max_allowed_end
            fade_out_applied = True

    trimmed_samples = max(0, trim_end - trim_start)
    duration_sec = trimmed_samples / float(sr)
    if duration_sec < min_sec:
        raise AudioPreprocessError(
            f"Detected speech duration ({duration_sec:.2f}s) is shorter than "
            f"minimum required {min_sec:.2f}s.",
            duration_sec=round(duration_sec, 3),
        )

    return trim_start, trim_end, soft_trimmed, fade_out_applied


def apply_fade_out(
    audio: np.ndarray,
    sr: int,
    fade_ms: float = DEFAULT_FADE_OUT_MS,
) -> np.ndarray:
    """Apply a short linear fade-out to avoid click artifacts on hard-capped trims."""
    out = np.array(audio, dtype=np.float32, copy=True)
    if out.size == 0 or fade_ms <= 0:
        return out
    fade_samples = min(out.size, max(1, round(fade_ms * sr / 1000.0)))
    ramp = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    out[-fade_samples:] *= ramp
    return out


def compute_peak_dbfs(audio: np.ndarray) -> float:
    """Compute sample peak amplitude in dBFS."""
    if audio.size == 0:
        return -120.0
    peak = float(np.max(np.abs(audio)))
    if peak <= 0.0:
        return -120.0
    return round(20.0 * math.log10(peak), 2)


def preprocess_audio(
    input_path: Path,
    output_path: Path,
    *,
    sr: int = 48000,
    target_lufs: float = -18.0,
    max_sec: float = 8.5,
    min_sec: float = 3.0,
    pad_ms: float = 150.0,
) -> dict[str, Any]:
    """Execute the full reference-audio preprocessing pipeline and return a JSON-ready report."""
    if sr <= 0:
        raise AudioPreprocessError(f"--sr must be positive (got {sr}).")
    if min_sec <= 0:
        raise AudioPreprocessError(f"--min-sec must be positive (got {min_sec}).")
    if max_sec <= min_sec:
        raise AudioPreprocessError(
            f"--max-sec ({max_sec}) must be greater than --min-sec ({min_sec})."
        )
    if pad_ms < 0:
        raise AudioPreprocessError(f"--pad-ms must be non-negative (got {pad_ms}).")
    if not input_path.is_file():
        raise AudioPreprocessError(f"Input audio file not found: {input_path}")

    with tempfile.TemporaryDirectory(prefix="preprocess_audio_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        full_wav_path = tmp_path / "clean_full.wav"
        vad_wav_path = tmp_path / "vad_16k.wav"

        run_ffmpeg_preprocess(
            input_path,
            full_wav_path,
            vad_wav_path,
            sr=sr,
            target_lufs=target_lufs,
        )

        audio_full, actual_sr = read_wav_float32(full_wav_path)
        audio_16k, vad_sr = read_wav_float32(vad_wav_path)

        if actual_sr != sr:
            raise AudioPreprocessError(
                f"Expected {sr}Hz from FFmpeg, got {actual_sr}Hz."
            )
        if vad_sr != VAD_SAMPLE_RATE:
            raise AudioPreprocessError(
                f"Expected {VAD_SAMPLE_RATE}Hz for VAD input, got {vad_sr}Hz."
            )

        speech_timestamps = detect_speech_segments_16k(audio_16k)
        trim_start, trim_end, soft_trimmed, fade_out_applied = compute_trim_bounds(
            speech_timestamps,
            total_samples=int(audio_full.size),
            sr=sr,
            min_sec=min_sec,
            max_sec=max_sec,
            pad_ms=pad_ms,
        )

        trimmed_audio = audio_full[trim_start:trim_end]
        if fade_out_applied:
            trimmed_audio = apply_fade_out(trimmed_audio, sr=sr)

        write_wav_pcm16(output_path, trimmed_audio, sr)

        duration_sec = round(float(trimmed_audio.size) / float(sr), 3)
        peak_dbfs = compute_peak_dbfs(trimmed_audio)

        return {
            "status": "OK",
            "output_path": str(output_path),
            "duration_sec": duration_sec,
            "sample_rate": sr,
            "channels": 1,
            "peak_dbfs": peak_dbfs,
            "target_lufs": target_lufs,
            "speech_segments": len(speech_timestamps),
            "soft_trimmed": soft_trimmed,
            "fade_out_applied": fade_out_applied,
        }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = preprocess_audio(
            input_path=Path(args.input),
            output_path=Path(args.output),
            sr=args.sr,
            target_lufs=args.target_lufs,
            max_sec=args.max_sec,
            min_sec=args.min_sec,
            pad_ms=args.pad_ms,
        )
        print(json.dumps(report, ensure_ascii=False))
        return 0
    except AudioPreprocessError as exc:
        err_report: dict[str, Any] = {
            "status": "ERROR",
            "error": str(exc),
            "sample_rate": args.sr,
        }
        if exc.duration_sec is not None:
            err_report["duration_sec"] = exc.duration_sec
        print(json.dumps(err_report, ensure_ascii=False))
        return 1
    except Exception as exc:  # pragma: no cover
        err_report = {
            "status": "ERROR",
            "error": f"Unexpected error: {exc}",
            "sample_rate": args.sr,
        }
        print(json.dumps(err_report, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
