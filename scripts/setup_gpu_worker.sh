#!/usr/bin/env bash
# ==============================================================================
# 1-Click GPU Worker Setup & Launcher: LiveTalking + MuseTalk 1.5
# Compatible with Google Colab Free (T4 16GB), Vast.ai, and RunPod
# ==============================================================================
set -euo pipefail

WORKDIR="${WORKDIR:-/workspace/LiveTalking}"
LIVETALKING_REPO="${LIVETALKING_REPO:-https://github.com/lipku/LiveTalking.git}"
LISTEN_PORT="${LISTEN_PORT:-8010}"
TRANSPORT="${TRANSPORT:-webrtc}"          # webrtc (default) | rtmp
RTMP_URL="${RTMP_URL:-}"                  # required if TRANSPORT=rtmp
CUSTOM_VIDEO_CONFIG="${CUSTOM_VIDEO_CONFIG:-}"
AVATAR_ID="${AVATAR_ID:-host_vn_01}"
BATCH_SIZE="${BATCH_SIZE:-4}"
TUNNEL_PROVIDER="${TUNNEL_PROVIDER:-cloudflared}" # cloudflared | ngrok
NGROK_AUTHTOKEN="${NGROK_AUTHTOKEN:-}"

echo "=================================================================="
echo " [1/5] Checking NVIDIA GPU..."
echo "=================================================================="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Please run on a CUDA GPU instance (T4/L4/RTX)."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=================================================================="
echo " [2/5] Installing system tools (ffmpeg, git-lfs) & cloning LiveTalking..."
echo "=================================================================="
if command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq ffmpeg git git-lfs wget curl >/dev/null
fi

mkdir -p "$(dirname "$WORKDIR")"
if [ ! -d "$WORKDIR/.git" ]; then
  git clone --depth 1 "$LIVETALKING_REPO" "$WORKDIR"
else
  echo "LiveTalking repo already exists at $WORKDIR — skipping clone."
fi
cd "$WORKDIR"

echo "=================================================================="
echo " [3/5] Installing Python dependencies & MuseTalk 1.5 weights..."
echo "=================================================================="
python3 -m pip install -q --upgrade pip
if [ -f requirements.txt ]; then
  python3 -m pip install -q -r requirements.txt
fi
python3 -m pip install -q huggingface_hub gdown

mkdir -p models/musetalk models/dwpose models/face-parse-bisent models/sd-vae-ft-mse models/whisper
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download

downloads = [
    ("TMElyralab/MuseTalk", "models/musetalk", ["musetalkV15/*"]),
    ("stabilityai/sd-vae-ft-mse", "models/sd-vae-ft-mse", None),
    ("openai/whisper-tiny", "models/whisper", None),
]
for repo_id, local_dir, allow_patterns in downloads:
    if os.path.isdir(local_dir) and os.listdir(local_dir):
        print(f"Weights already present in {local_dir}, skipping {repo_id}.")
        continue
    print(f"Downloading {repo_id} -> {local_dir} ...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            allow_patterns=allow_patterns,
            local_dir_use_symlinks=False,
        )
    except Exception as exc:
        print(f"WARN: Failed to download {repo_id}: {exc}")
PY
ln -sfn "${WORKDIR}/models/sd-vae-ft-mse" "${WORKDIR}/models/sd-vae"

echo "=================================================================="
echo " [4/5] Starting public tunnel to port ${LISTEN_PORT}..."
echo "=================================================================="
TUNNEL_LOG="/tmp/livetalking_tunnel.log"
rm -f "$TUNNEL_LOG"

if [ "$TUNNEL_PROVIDER" = "ngrok" ] && [ -n "$NGROK_AUTHTOKEN" ]; then
  if ! command -v ngrok >/dev/null 2>&1; then
    curl -sSL https://ngrok-agent.s3.amazonaws.com/ngrok.asc | tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null || true
    python3 -m pip install -q pyngrok
  fi
  python3 - "$LISTEN_PORT" "$NGROK_AUTHTOKEN" >"$TUNNEL_LOG" 2>&1 &
  sleep 3
else
  if ! command -v cloudflared >/dev/null 2>&1; then
    wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
    chmod +x /usr/local/bin/cloudflared
  fi
  nohup cloudflared tunnel --url "http://127.0.0.1:${LISTEN_PORT}" --no-autoupdate >"$TUNNEL_LOG" 2>&1 &
  TUNNEL_PID=$!
  echo "Waiting for Cloudflare quick tunnel URL (PID=${TUNNEL_PID})..."
  for _ in $(seq 1 20); do
    PUBLIC_URL=$(grep -Eo 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n 1 || true)
    if [ -n "$PUBLIC_URL" ]; then
      break
    fi
    sleep 1
  done
  echo "=================================================================="
  if [ -n "${PUBLIC_URL:-}" ]; then
    echo " PUBLIC LIVETALKING URL: ${PUBLIC_URL}"
    echo " -> Paste this into your Mac configs/app_config.yaml (livetalking.base_url)"
    echo "    or Web Control Room -> Colab LiveTalking URL"
  else
    echo " WARN: Could not detect tunnel URL yet. Check $TUNNEL_LOG"
  fi
  echo "=================================================================="
fi

echo "=================================================================="
echo " [5/5] Launching LiveTalking (MuseTalk 1.5, port=${LISTEN_PORT})..."
echo "=================================================================="
CMD=(
  python3 app.py
  --model musetalk
  --transport "$TRANSPORT"
  --listenport "$LISTEN_PORT"
  --batch_size "$BATCH_SIZE"
  --avatar_id "$AVATAR_ID"
)

if [ -n "$CUSTOM_VIDEO_CONFIG" ] && [ -f "$CUSTOM_VIDEO_CONFIG" ]; then
  echo "Using custom gesture clips config: $CUSTOM_VIDEO_CONFIG"
  CMD+=(--customvideo_config "$CUSTOM_VIDEO_CONFIG")
fi

if [ "$TRANSPORT" = "rtmp" ] && [ -n "$RTMP_URL" ]; then
  CMD+=(--push_url "$RTMP_URL")
fi

echo "Executing: ${CMD[*]}"
exec "${CMD[@]}"
