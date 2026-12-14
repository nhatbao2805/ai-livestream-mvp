#!/usr/bin/env python3
"""Idempotent weight downloader for Google Colab (MuseTalk 1.5 + LiveTalking + VieNeu-TTS).

Downloads all required model weights into `MODELS_DIR` (default:
`/content/drive/MyDrive/ai-livestream-cache/models`) and pre-fetches VieNeu-TTS
weights into `HF_HOME`.

Weight sources:
1. TMElyralab/MuseTalk -> musetalkV15/musetalk.json, musetalkV15/unet.pth
2. yzd-v/DWPose -> dwpose/dw-ll_ucoco_384.pth
3. ManyOtherFunctions/face-parse-bisent (fallback: gdown) -> face-parse-bisent/79999_iter.pth
4. PyTorch CDN (fallback: ManyOtherFunctions/face-parse-bisent) -> face-parse-bisent/resnet18-5c106cde.pth
5. stabilityai/sd-vae-ft-mse -> sd-vae-ft-mse/ (+ relative symlink sd-vae -> sd-vae-ft-mse)
6. openai/whisper-tiny -> whisper/ (+ relative symlink whisper-tiny -> whisper)
7. VieNeu-TTS (v3turbo, cpu, int8) -> cached into HF_HOME (non-fatal if optional)
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MODELS_DIR = "/content/drive/MyDrive/ai-livestream-cache/models"
BISENT_GDOWN_ID = "154JgKpzCPW82qINcVieuPH3fZ2e0P812"
RESNET18_URL = "https://download.pytorch.org/models/resnet18-5c106cde.pth"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _hf_hub_download(repo_id: str, filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "filename": filename,
        "local_dir": str(local_dir),
    }
    if "local_dir_use_symlinks" in inspect.signature(hf_hub_download).parameters:
        kwargs["local_dir_use_symlinks"] = False
    downloaded = hf_hub_download(**kwargs)
    return Path(downloaded)


def _hf_snapshot_download(
    repo_id: str,
    local_dir: Path,
    ignore_patterns: list[str] | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "local_dir": str(local_dir),
    }
    if ignore_patterns:
        kwargs["ignore_patterns"] = ignore_patterns
    if "local_dir_use_symlinks" in inspect.signature(snapshot_download).parameters:
        kwargs["local_dir_use_symlinks"] = False
    downloaded = snapshot_download(**kwargs)
    return Path(downloaded)


def _download_url_atomic(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ai-livestream-mvp/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as fh:
            shutil.copyfileobj(resp, fh, length=1024 * 1024)
        if not _is_nonempty_file(tmp_path):
            raise RuntimeError(f"Downloaded empty file from {url}")
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _download_via_gdown(file_id: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown  # type: ignore[import-not-found]

        out = gdown.download(id=file_id, output=str(dest), quiet=False)
        if out and _is_nonempty_file(dest):
            return
        raise RuntimeError(f"gdown returned {out!r} for id={file_id}")
    except ImportError:
        gdown_bin = shutil.which("gdown")
        if not gdown_bin:
            raise RuntimeError(
                "gdown is not installed (pip install gdown) and HF download failed."
            )
        subprocess.run(
            [gdown_bin, "--id", file_id, "-O", str(dest)],
            check=True,
        )
        if not _is_nonempty_file(dest):
            raise RuntimeError(f"gdown CLI produced empty/missing file at {dest}")


def _ensure_relative_symlink(link_path: Path, target_name: str) -> str:
    """Ensure `link_path` is a relative symlink pointing to `target_name`."""
    if link_path.is_symlink():
        current = os.readlink(link_path)
        if current == target_name:
            return "cached"
        link_path.unlink()
    elif link_path.exists():
        # Do not destroy an existing real directory/file unexpectedly
        return "existing_non_symlink"
    link_path.symlink_to(target_name)
    return "created"


def download_musetalk_v15(models_dir: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for rel_path in ("musetalkV15/musetalk.json", "musetalkV15/unet.pth"):
        dest = models_dir / rel_path
        if _is_nonempty_file(dest):
            _log(f"[SKIP] Already cached: {dest}")
            status = "cached"
        else:
            _log(f"[DOWN] TMElyralab/MuseTalk -> {rel_path} ...")
            _hf_hub_download("TMElyralab/MuseTalk", rel_path, models_dir)
            if not _is_nonempty_file(dest):
                raise RuntimeError(f"Expected file missing after download: {dest}")
            _log(f"[OK] Saved: {dest}")
            status = "downloaded"
        results.append(
            {
                "name": rel_path,
                "path": str(dest),
                "source": "hf:TMElyralab/MuseTalk",
                "status": status,
                "size_bytes": dest.stat().st_size,
                "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
            }
        )
    return results


def download_dwpose(models_dir: Path) -> dict[str, Any]:
    dest = models_dir / "dwpose" / "dw-ll_ucoco_384.pth"
    if _is_nonempty_file(dest):
        _log(f"[SKIP] Already cached: {dest}")
        status = "cached"
    else:
        _log("[DOWN] yzd-v/DWPose -> dwpose/dw-ll_ucoco_384.pth ...")
        _hf_hub_download("yzd-v/DWPose", "dw-ll_ucoco_384.pth", dest.parent)
        if not _is_nonempty_file(dest):
            raise RuntimeError(f"Expected file missing after download: {dest}")
        _log(f"[OK] Saved: {dest}")
        status = "downloaded"
    return {
        "name": "dwpose/dw-ll_ucoco_384.pth",
        "path": str(dest),
        "source": "hf:yzd-v/DWPose",
        "status": status,
        "size_bytes": dest.stat().st_size,
        "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
    }


def download_face_parse_bisent(models_dir: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    bisent_dir = models_dir / "face-parse-bisent"
    bisent_dir.mkdir(parents=True, exist_ok=True)

    # 1. 79999_iter.pth (HF ManyOtherFunctions/face-parse-bisent -> fallback gdown)
    bisent_path = bisent_dir / "79999_iter.pth"
    if _is_nonempty_file(bisent_path):
        _log(f"[SKIP] Already cached: {bisent_path}")
        status = "cached"
        source = "cache"
    else:
        source = "hf:ManyOtherFunctions/face-parse-bisent"
        try:
            _log("[DOWN] ManyOtherFunctions/face-parse-bisent -> 79999_iter.pth ...")
            _hf_hub_download(
                "ManyOtherFunctions/face-parse-bisent",
                "79999_iter.pth",
                bisent_dir,
            )
            if not _is_nonempty_file(bisent_path):
                raise RuntimeError(f"Missing {bisent_path} after HF download")
            _log(f"[OK] Saved: {bisent_path}")
            status = "downloaded"
        except Exception as hf_exc:
            _log(
                f"[WARN] HF download for 79999_iter.pth failed ({hf_exc}); "
                f"falling back to gdown id={BISENT_GDOWN_ID} ..."
            )
            _download_via_gdown(BISENT_GDOWN_ID, bisent_path)
            _log(f"[OK] Saved via gdown: {bisent_path}")
            status = "downloaded"
            source = f"gdown:{BISENT_GDOWN_ID}"

    results.append(
        {
            "name": "face-parse-bisent/79999_iter.pth",
            "path": str(bisent_path),
            "source": source,
            "status": status,
            "size_bytes": bisent_path.stat().st_size,
            "size_mb": round(bisent_path.stat().st_size / (1024 * 1024), 2),
        }
    )

    # 2. resnet18-5c106cde.pth (PyTorch URL -> fallback HF ManyOtherFunctions/face-parse-bisent)
    resnet_path = bisent_dir / "resnet18-5c106cde.pth"
    if _is_nonempty_file(resnet_path):
        _log(f"[SKIP] Already cached: {resnet_path}")
        r_status = "cached"
        r_source = "cache"
    else:
        r_source = RESNET18_URL
        try:
            _log(f"[DOWN] PyTorch CDN -> {resnet_path.name} ...")
            _download_url_atomic(RESNET18_URL, resnet_path)
            _log(f"[OK] Saved: {resnet_path}")
            r_status = "downloaded"
        except Exception as url_exc:
            _log(
                f"[WARN] PyTorch CDN download failed ({url_exc}); "
                "falling back to HF ManyOtherFunctions/face-parse-bisent ..."
            )
            _hf_hub_download(
                "ManyOtherFunctions/face-parse-bisent",
                "resnet18-5c106cde.pth",
                bisent_dir,
            )
            if not _is_nonempty_file(resnet_path):
                raise RuntimeError(f"Missing {resnet_path} after HF fallback")
            _log(f"[OK] Saved via HF fallback: {resnet_path}")
            r_status = "downloaded"
            r_source = "hf:ManyOtherFunctions/face-parse-bisent"

    results.append(
        {
            "name": "face-parse-bisent/resnet18-5c106cde.pth",
            "path": str(resnet_path),
            "source": r_source,
            "status": r_status,
            "size_bytes": resnet_path.stat().st_size,
            "size_mb": round(resnet_path.stat().st_size / (1024 * 1024), 2),
        }
    )
    return results


def download_sd_vae(models_dir: Path) -> dict[str, Any]:
    vae_dir = models_dir / "sd-vae-ft-mse"
    is_cached = _is_nonempty_file(vae_dir / "config.json") and (
        _is_nonempty_file(vae_dir / "diffusion_pytorch_model.safetensors")
        or _is_nonempty_file(vae_dir / "diffusion_pytorch_model.bin")
    )
    if is_cached:
        _log(f"[SKIP] Already cached: {vae_dir}")
        status = "cached"
    else:
        _log("[DOWN] stabilityai/sd-vae-ft-mse ...")
        _hf_snapshot_download(
            "stabilityai/sd-vae-ft-mse",
            vae_dir,
            ignore_patterns=["*.ckpt", "*.msgpack", "*.h5", "*.ot"],
        )
        _log(f"[OK] Saved: {vae_dir}")
        status = "downloaded"

    symlink_path = models_dir / "sd-vae"
    symlink_status = _ensure_relative_symlink(symlink_path, "sd-vae-ft-mse")
    size_bytes = _dir_size_bytes(vae_dir)
    return {
        "name": "sd-vae-ft-mse",
        "path": str(vae_dir),
        "source": "hf:stabilityai/sd-vae-ft-mse",
        "status": status,
        "symlink": f"{symlink_path} -> sd-vae-ft-mse ({symlink_status})",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
    }


def download_whisper_tiny(models_dir: Path) -> dict[str, Any]:
    whisper_dir = models_dir / "whisper"
    is_cached = _is_nonempty_file(whisper_dir / "config.json") and (
        _is_nonempty_file(whisper_dir / "model.safetensors")
        or _is_nonempty_file(whisper_dir / "pytorch_model.bin")
    )
    if is_cached:
        _log(f"[SKIP] Already cached: {whisper_dir}")
        status = "cached"
    else:
        _log("[DOWN] openai/whisper-tiny ...")
        _hf_snapshot_download(
            "openai/whisper-tiny",
            whisper_dir,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
        )
        _log(f"[OK] Saved: {whisper_dir}")
        status = "downloaded"

    symlink_path = models_dir / "whisper-tiny"
    symlink_status = _ensure_relative_symlink(symlink_path, "whisper")
    size_bytes = _dir_size_bytes(whisper_dir)
    return {
        "name": "whisper",
        "path": str(whisper_dir),
        "source": "hf:openai/whisper-tiny",
        "status": status,
        "symlink": f"{symlink_path} -> whisper ({symlink_status})",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
    }


def prefetch_vieneu_tts(hf_cache_dir: Path) -> dict[str, Any]:
    _log("[TTS] Pre-fetching VieNeu-TTS (mode=v3turbo, backbone_device=cpu, precision=int8) ...")
    try:
        from vieneu import Vieneu  # type: ignore[import-not-found]

        tts = Vieneu(mode="v3turbo", backbone_device="cpu", precision="int8")
        del tts
        _log("[OK] VieNeu-TTS weights cached in HF_HOME.")
        size_bytes = _dir_size_bytes(hf_cache_dir)
        return {
            "name": "VieNeu-TTS",
            "path": str(hf_cache_dir),
            "source": "vieneu(mode=v3turbo,backbone_device=cpu,precision=int8)",
            "status": "cached",
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
        }
    except Exception as exc:
        _log(f"[WARN] VieNeu-TTS prefetch skipped/failed (non-fatal, will retry in Cell 6): {exc}")
        return {
            "name": "VieNeu-TTS",
            "path": str(hf_cache_dir),
            "source": "vieneu(mode=v3turbo,backbone_device=cpu,precision=int8)",
            "status": "warn_skipped",
            "error": str(exc),
            "size_bytes": _dir_size_bytes(hf_cache_dir),
            "size_mb": round(_dir_size_bytes(hf_cache_dir) / (1024 * 1024), 2),
        }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotent weight downloader for MuseTalk 1.5, LiveTalking, and VieNeu-TTS."
    )
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("MODELS_DIR", DEFAULT_MODELS_DIR),
        help=f"Target models directory (default: {DEFAULT_MODELS_DIR} or $MODELS_DIR).",
    )
    parser.add_argument(
        "--hf-cache-dir",
        default=os.environ.get("HF_HOME", ""),
        help="Optional HF_HOME cache directory (defaults to <models-dir>/../hf_cache).",
    )
    parser.add_argument(
        "--skip-tts",
        action="store_true",
        help="Skip optional VieNeu-TTS prefetch.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    hf_cache_dir = (
        Path(args.hf_cache_dir)
        if args.hf_cache_dir
        else models_dir.parent / "hf_cache"
    )
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache_dir)

    weights: list[dict[str, Any]] = []
    weights.extend(download_musetalk_v15(models_dir))
    weights.append(download_dwpose(models_dir))
    weights.extend(download_face_parse_bisent(models_dir))
    weights.append(download_sd_vae(models_dir))
    weights.append(download_whisper_tiny(models_dir))

    if not args.skip_tts:
        weights.append(prefetch_vieneu_tts(hf_cache_dir))

    total_bytes = sum(
        int(w.get("size_bytes", 0))
        for w in weights
        if w.get("name") != "VieNeu-TTS"
    )
    summary = {
        "status": "OK",
        "models_dir": str(models_dir),
        "hf_cache_dir": str(hf_cache_dir),
        "total_models_mb": round(total_bytes / (1024 * 1024), 2),
        "weights": weights,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
