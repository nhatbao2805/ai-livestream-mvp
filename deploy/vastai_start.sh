#!/usr/bin/env bash
# ==============================================================================
# AI Livestream MVP — 1-Command GPU Deployment Script (Vast.ai RTX 4090 / Linux)
# ==============================================================================
# Upgrades from Google Colab Free (T4) to a dedicated NVIDIA GPU server
# (e.g. Vast.ai / RunPod RTX 4090 24GB) with ZERO application code changes.
#
# Services started:
#   1. VieNeu-TTS FastAPI Bridge  -> 0.0.0.0:${TTS_PORT} (default 8001)
#   2. LiveTalking (MuseTalk 1.5) -> 0.0.0.0:${LIVETALKING_PORT} (default 8010)
#   3. Optional Cloudflare Quick Tunnels (ENABLE_CLOUDFLARED=1) or direct ports
#
# Usage:
#   bash deploy/vastai_start.sh
#
# Common overrides:
#   TTS_DEVICE=cuda BATCH_SIZE=8 MAX_SESSION=2 bash deploy/vastai_start.sh
#   ENABLE_CLOUDFLARED=0 PUBLIC_HOST=1.2.3.4 bash deploy/vastai_start.sh
# ==============================================================================

set -euo pipefail

# ------------------------------------------------------------------------------
# 1. Configurable Environment Variables (SSOT defaults from docs/PLAN.md)
# ------------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
LIVETALKING_DIR="${LIVETALKING_DIR:-/workspace/LiveTalking}"
CACHE_DIR="${CACHE_DIR:-/workspace/ai-livestream-cache}"
LIVETALKING_ENV_DIR="${LIVETALKING_ENV_DIR:-/workspace/envs/livetalking}"

AVATAR_ID="${AVATAR_ID:-host_vn_01}"
VOICE_NAME="${VOICE_NAME:-user_clone}"
TTS_PORT="${TTS_PORT:-8001}"
LIVETALKING_PORT="${LIVETALKING_PORT:-8010}"

# Use TTS_DEVICE=cpu (0 GB VRAM) by default; set TTS_DEVICE=cuda on 24GB RTX 4090
TTS_DEVICE="${TTS_DEVICE:-cpu}"
TTS_MODE="${TTS_MODE:-v3turbo}"
TTS_PRECISION="${TTS_PRECISION:-int8}"

BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_SESSION="${MAX_SESSION:-2}"
ENABLE_CLOUDFLARED="${ENABLE_CLOUDFLARED:-1}"

# Optional tuning / paths
USE_ISOLATED_ENV="${USE_ISOLATED_ENV:-1}"
VOICE_REF_PATH="${VOICE_REF_PATH:-${REPO_DIR}/data/voice_ref/ref_clean.wav}"
RAW_AVATAR_VIDEO="${RAW_AVATAR_VIDEO:-${REPO_DIR}/data/avatar_ref/raw_host.mp4}"
PROCESSED_AVATAR_VIDEO="${PROCESSED_AVATAR_VIDEO:-${REPO_DIR}/data/avatar_ref/processed_host_25fps.mp4}"
CUSTOM_VIDEO_CONFIG="${CUSTOM_VIDEO_CONFIG:-${CACHE_DIR}/gesture_clips/custom_config.json}"
GESTURE_CLIP_COUNT="${GESTURE_CLIP_COUNT:-7}"
GESTURE_LOOP_MODE="${GESTURE_LOOP_MODE:-boomerang}"
MAX_HEIGHT="${MAX_HEIGHT:-720}"
BBOX_SHIFT="${BBOX_SHIFT:-0}"
STUN_URL="${STUN_URL:-stun:stun.l.google.com:19302}"
PUBLIC_HOST="${PUBLIC_HOST:-${PUBLIC_IPADDR:-}}"
LOG_DIR="${LOG_DIR:-${CACHE_DIR}/logs}"

MODELS_CACHE_DIR="${CACHE_DIR}/models"
AVATARS_CACHE_DIR="${CACHE_DIR}/avatars"
HF_CACHE_DIR="${HF_HOME:-${CACHE_DIR}/hf_cache}"

export AVATAR_ID VOICE_NAME TTS_MODE TTS_DEVICE TTS_PRECISION VOICE_REF_PATH
export TTS_SERVER_URL="http://127.0.0.1:${TTS_PORT}"
export LIVETALKING_URL="http://127.0.0.1:${LIVETALKING_PORT}"
export HF_HOME="${HF_CACHE_DIR}"
export HUGGINGFACE_HUB_CACHE="${HF_CACHE_DIR}"

# ------------------------------------------------------------------------------
# 2. Logging & Clean Process Shutdown Trap
# ------------------------------------------------------------------------------
PIDS=()
CLEANUP_DONE=0
TTS_PID=""
LT_PID=""
CF_LT_PID=""
CF_TTS_PID=""

log_info() { echo "[INFO] $*"; }
log_warn() { echo "[WARN] $*" >&2; }
log_err()  { echo "[ERROR] $*" >&2; }

cleanup() {
  if [ "${CLEANUP_DONE}" -eq 1 ]; then
    return 0
  fi
  CLEANUP_DONE=1
  trap - EXIT INT TERM

  echo ""
  log_info "Stopping spawned background services..."

  local pid
  for pid in "${PIDS[@]:-}"; do
    if [ -n "${pid}" ] && kill -0 "${pid}" >/dev/null 2>&1; then
      kill -TERM "${pid}" >/dev/null 2>&1 || true
    fi
  done

  # Wait up to 5 seconds for graceful shutdown
  local deadline=$((SECONDS + 5))
  while [ "${SECONDS}" -lt "${deadline}" ]; do
    local any_alive=0
    for pid in "${PIDS[@]:-}"; do
      if [ -n "${pid}" ] && kill -0 "${pid}" >/dev/null 2>&1; then
        any_alive=1
        break
      fi
    done
    [ "${any_alive}" -eq 0 ] && break
    sleep 0.5
  done

  # Force-kill any remaining child processes
  for pid in "${PIDS[@]:-}"; do
    if [ -n "${pid}" ] && kill -0 "${pid}" >/dev/null 2>&1; then
      kill -KILL "${pid}" >/dev/null 2>&1 || true
    fi
  done

  wait >/dev/null 2>&1 || true
  log_info "All background processes stopped cleanly."
}

trap cleanup EXIT INT TERM

# ------------------------------------------------------------------------------
# 3. GPU Verification (nvidia-smi)
# ------------------------------------------------------------------------------
log_info "=== Step 1/8: Checking NVIDIA GPU ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  log_err "nvidia-smi not found. This script requires an NVIDIA CUDA GPU host (e.g. Vast.ai RTX 4090)."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader

# ------------------------------------------------------------------------------
# 4. System Packages (ffmpeg, espeak-ng, curl, git)
# ------------------------------------------------------------------------------
log_info "=== Step 2/8: Checking system packages (ffmpeg, espeak-ng, curl, git) ==="
MISSING_PKGS=()
command -v ffmpeg    >/dev/null 2>&1 || MISSING_PKGS+=(ffmpeg)
command -v espeak-ng >/dev/null 2>&1 || MISSING_PKGS+=(espeak-ng)
command -v curl      >/dev/null 2>&1 || MISSING_PKGS+=(curl)
command -v git       >/dev/null 2>&1 || MISSING_PKGS+=(git)
command -v bzip2     >/dev/null 2>&1 || MISSING_PKGS+=(bzip2)

if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
  log_info "Missing system packages: ${MISSING_PKGS[*]}"
  if [ "${EUID:-$(id -u)}" -eq 0 ]; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_PKGS[@]}"
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_PKGS[@]}"
  else
    log_err "Cannot install missing packages (${MISSING_PKGS[*]}): not root and sudo unavailable."
    exit 1
  fi
else
  log_info "All required system packages are already installed."
fi

# ------------------------------------------------------------------------------
# 5. Persistent Cache, LiveTalking Clone & Symlinks
# ------------------------------------------------------------------------------
log_info "=== Step 3/8: Preparing persistent cache & lipku/LiveTalking ==="
mkdir -p "${MODELS_CACHE_DIR}" "${AVATARS_CACHE_DIR}" "${HF_CACHE_DIR}" "${LOG_DIR}"

if [ ! -d "${LIVETALKING_DIR}/.git" ]; then
  log_info "Cloning lipku/LiveTalking into ${LIVETALKING_DIR}..."
  mkdir -p "$(dirname "${LIVETALKING_DIR}")"
  git clone --depth 1 https://github.com/lipku/LiveTalking.git "${LIVETALKING_DIR}"
else
  log_info "LiveTalking already present at ${LIVETALKING_DIR}."
fi

ensure_symlink() {
  local link_path="$1"
  local target_path="$2"

  mkdir -p "$(dirname "${link_path}")" "${target_path}"

  if [ -L "${link_path}" ]; then
    local current_target
    current_target="$(readlink "${link_path}")"
    if [ "${current_target}" = "${target_path}" ]; then
      return 0
    fi
    rm -f "${link_path}"
  elif [ -d "${link_path}" ]; then
    # Preserve any existing files before replacing directory with symlink
    if [ -n "$(ls -A "${link_path}" 2>/dev/null || true)" ]; then
      cp -rn "${link_path}/." "${target_path}/" 2>/dev/null || true
    fi
    rm -rf "${link_path}"
  fi

  ln -s "${target_path}" "${link_path}"
}

ensure_symlink "${LIVETALKING_DIR}/models" "${MODELS_CACHE_DIR}"
ensure_symlink "${LIVETALKING_DIR}/data/avatars" "${AVATARS_CACHE_DIR}"
log_info "Symlinks ready: ${LIVETALKING_DIR}/models -> ${MODELS_CACHE_DIR}"
log_info "Symlinks ready: ${LIVETALKING_DIR}/data/avatars -> ${AVATARS_CACHE_DIR}"

# ------------------------------------------------------------------------------
# 6. Python Environment & Dependencies (Isolated Env or Current Python)
# ------------------------------------------------------------------------------
log_info "=== Step 4/8: Resolving Python environment & dependencies ==="

check_core_imports() {
  local py="$1"
  "${py}" -c "import torch, mmcv, mmdet, mmpose, aiortc, diffusers, transformers, vieneu, fastapi, uvicorn" >/dev/null 2>&1
}

PY_BIN="${PYTHON_BIN:-}"
if [ -n "${PY_BIN}" ]; then
  if [ ! -x "${PY_BIN}" ]; then
    log_err "PYTHON_BIN=${PY_BIN} is not executable."
    exit 1
  fi
  log_info "Using explicit PYTHON_BIN=${PY_BIN}"
elif [ -x "${LIVETALKING_ENV_DIR}/bin/python" ]; then
  PY_BIN="${LIVETALKING_ENV_DIR}/bin/python"
  log_info "Using existing isolated LiveTalking env: ${PY_BIN}"
elif command -v python3 >/dev/null 2>&1 && check_core_imports "$(command -v python3)"; then
  PY_BIN="$(command -v python3)"
  log_info "Current Python environment already has all required dependencies: ${PY_BIN}"
elif [ "${USE_ISOLATED_ENV}" = "1" ] && [ -f "${REPO_DIR}/scripts/colab_setup_env.sh" ]; then
  log_info "Provisioning isolated Python 3.10 + CUDA env at ${LIVETALKING_ENV_DIR}..."
  LIVETALKING_ENV_DIR="${LIVETALKING_ENV_DIR}" MVP_DIR="${REPO_DIR}" \
    bash "${REPO_DIR}/scripts/colab_setup_env.sh"
  PY_BIN="${LIVETALKING_ENV_DIR}/bin/python"
else
  PY_BIN="$(command -v python3 || command -v python)"
  if [ -z "${PY_BIN}" ]; then
    log_err "No Python interpreter found."
    exit 1
  fi
  log_info "Installing missing dependencies into current Python env: ${PY_BIN}"
fi

if ! check_core_imports "${PY_BIN}"; then
  log_info "Some dependencies are missing in ${PY_BIN}; installing requirements..."
  if [ -f "${REPO_DIR}/avatar/requirements-avatar.txt" ]; then
    "${PY_BIN}" -m pip install -q --no-cache-dir -r "${REPO_DIR}/avatar/requirements-avatar.txt"
  fi
  if [ -f "${REPO_DIR}/requirements-voice.txt" ]; then
    "${PY_BIN}" -m pip install -q --no-cache-dir -r "${REPO_DIR}/requirements-voice.txt"
  fi
  if ! check_core_imports "${PY_BIN}"; then
    log_err "Core Python imports still failing in ${PY_BIN}. Check pip logs above."
    exit 1
  fi
fi

log_info "Python ready: $("${PY_BIN}" --version)"

# ------------------------------------------------------------------------------
# 7. Model Weights (Idempotent Download)
# ------------------------------------------------------------------------------
log_info "=== Step 5/8: Ensuring MuseTalk 1.5 + VieNeu-TTS weights ==="
weights_present() {
  [ -s "${MODELS_CACHE_DIR}/musetalkV15/musetalk.json" ] \
    && [ -s "${MODELS_CACHE_DIR}/musetalkV15/unet.pth" ] \
    && [ -s "${MODELS_CACHE_DIR}/dwpose/dw-ll_ucoco_384.pth" ] \
    && [ -s "${MODELS_CACHE_DIR}/face-parse-bisent/79999_iter.pth" ] \
    && [ -s "${MODELS_CACHE_DIR}/face-parse-bisent/resnet18-5c106cde.pth" ] \
    && [ -s "${MODELS_CACHE_DIR}/sd-vae-ft-mse/config.json" ] \
    && [ -s "${MODELS_CACHE_DIR}/whisper/config.json" ]
}

if weights_present; then
  log_info "All core MuseTalk weights already cached in ${MODELS_CACHE_DIR}."
else
  log_info "Downloading missing weights via scripts/download_colab_weights.py..."
  "${PY_BIN}" "${REPO_DIR}/scripts/download_colab_weights.py" \
    --models-dir "${MODELS_CACHE_DIR}" \
    --hf-cache-dir "${HF_CACHE_DIR}"
fi

# ------------------------------------------------------------------------------
# 8. Avatar Preprocessing (Skip if Cached)
# ------------------------------------------------------------------------------
log_info "=== Step 6/8: Checking avatar cache (${AVATAR_ID}) ==="
AVATAR_CACHE_DIR="${LIVETALKING_DIR}/data/avatars/${AVATAR_ID}"

avatar_cache_ready() {
  [ -f "${AVATAR_CACHE_DIR}/coords.pkl" ] \
    && [ -d "${AVATAR_CACHE_DIR}/full_imgs" ] \
    && [ -n "$(ls -A "${AVATAR_CACHE_DIR}/full_imgs" 2>/dev/null || true)" ]
}

if avatar_cache_ready; then
  log_info "Avatar cache already ready at ${AVATAR_CACHE_DIR}; skipping preprocess_video.py."
else
  if [ ! -f "${RAW_AVATAR_VIDEO}" ]; then
    log_err "Avatar cache missing at ${AVATAR_CACHE_DIR} AND raw video not found at ${RAW_AVATAR_VIDEO}."
    log_err "Upload a 30-60s host video to ${RAW_AVATAR_VIDEO} (or set RAW_AVATAR_VIDEO=/path/to/video.mp4) and re-run."
    exit 1
  fi
  log_info "Generating avatar cache for ${AVATAR_ID} via scripts/preprocess_video.py..."
  "${PY_BIN}" "${REPO_DIR}/scripts/preprocess_video.py" \
    --input "${RAW_AVATAR_VIDEO}" \
    --output "${PROCESSED_AVATAR_VIDEO}" \
    --avatar_id "${AVATAR_ID}" \
    --max_height "${MAX_HEIGHT}" \
    --bbox_shift "${BBOX_SHIFT}" \
    --livetalking_dir "${LIVETALKING_DIR}" \
    --run_genavatar \
    --skip_if_exists
fi

# ------------------------------------------------------------------------------
# 9. Start Services: VieNeu-TTS (:8001) & LiveTalking (:8010)
# ------------------------------------------------------------------------------
log_info "=== Step 7/8: Starting TTS Service (:${TTS_PORT}) & LiveTalking (:${LIVETALKING_PORT}) ==="

TTS_LOG="${LOG_DIR}/tts_service.log"
LT_LOG="${LOG_DIR}/livetalking.log"

(
  cd "${REPO_DIR}"
  export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
  exec "${PY_BIN}" -m uvicorn voice.tts_service:app \
    --host 0.0.0.0 \
    --port "${TTS_PORT}" \
    --workers 1
) >"${TTS_LOG}" 2>&1 &
TTS_PID=$!
PIDS+=("${TTS_PID}")
log_info "Started VieNeu-TTS (PID ${TTS_PID}, device=${TTS_DEVICE}, mode=${TTS_MODE}, precision=${TTS_PRECISION})"

# Poll /health until HTTP 200 OK (up to 180s for first-time model load)
TTS_HEALTH_URL="http://127.0.0.1:${TTS_PORT}/health"
TTS_TIMEOUT="${TTS_STARTUP_TIMEOUT:-180}"
TTS_READY=0
for ((i = 1; i <= TTS_TIMEOUT; i++)); do
  if ! kill -0 "${TTS_PID}" >/dev/null 2>&1; then
    log_err "TTS service exited unexpectedly during startup. Last 40 lines of ${TTS_LOG}:"
    tail -n 40 "${TTS_LOG}" >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 2 "${TTS_HEALTH_URL}" >/dev/null 2>&1; then
    TTS_READY=1
    break
  fi
  sleep 1
done

if [ "${TTS_READY}" -ne 1 ]; then
  log_err "Timed out waiting for ${TTS_HEALTH_URL} after ${TTS_TIMEOUT}s. Last 40 lines of ${TTS_LOG}:"
  tail -n 40 "${TTS_LOG}" >&2 || true
  exit 1
fi
log_info "TTS service healthy: $(curl -fsS "${TTS_HEALTH_URL}")"

# Auto-generate local gesture/idle clips if CUSTOM_VIDEO_CONFIG is missing and source video exists
if [ -n "${CUSTOM_VIDEO_CONFIG}" ] && [ ! -f "${CUSTOM_VIDEO_CONFIG}" ]; then
  GESTURE_SRC_VIDEO=""
  if [ -f "${PROCESSED_AVATAR_VIDEO}" ]; then
    GESTURE_SRC_VIDEO="${PROCESSED_AVATAR_VIDEO}"
  elif [ -f "${RAW_AVATAR_VIDEO}" ]; then
    GESTURE_SRC_VIDEO="${RAW_AVATAR_VIDEO}"
  fi
  if [ -n "${GESTURE_SRC_VIDEO}" ] && [ -f "${REPO_DIR}/scripts/prepare_gesture_clips.py" ]; then
    GESTURE_OUT_DIR="$(dirname "${CUSTOM_VIDEO_CONFIG}")"
    log_info "Generating ${GESTURE_CLIP_COUNT} ${GESTURE_LOOP_MODE} gesture clips into ${GESTURE_OUT_DIR}..."
    "${PY_BIN}" "${REPO_DIR}/scripts/prepare_gesture_clips.py" \
      --input "${GESTURE_SRC_VIDEO}" \
      --out-dir "${GESTURE_OUT_DIR}" \
      --count "${GESTURE_CLIP_COUNT}" \
      --loop-mode "${GESTURE_LOOP_MODE}" \
      --max-height "${MAX_HEIGHT}" || log_warn "Gesture clip generation failed; continuing without customvideo_config."
  fi
fi

# Build LiveTalking CLI arguments (include optional --batch_size / --stun / --customvideo_config if supported)
LT_ARGS=(
  app.py
  --transport webrtc
  --model musetalk
  --avatar_id "${AVATAR_ID}"
  --listenport "${LIVETALKING_PORT}"
  --max_session "${MAX_SESSION}"
)

LT_HELP="$(cd "${LIVETALKING_DIR}" && "${PY_BIN}" app.py --help 2>&1 || true)"
if printf '%s' "${LT_HELP}" | grep -q -- '--batch_size'; then
  LT_ARGS+=(--batch_size "${BATCH_SIZE}")
fi
if [ -n "${STUN_URL}" ] && printf '%s' "${LT_HELP}" | grep -q -- '--stun'; then
  LT_ARGS+=(--stun "${STUN_URL}")
fi
if [ -n "${CUSTOM_VIDEO_CONFIG}" ] && [ -f "${CUSTOM_VIDEO_CONFIG}" ] && printf '%s' "${LT_HELP}" | grep -q -- '--customvideo_config'; then
  log_info "Enabling custom gesture/idle clips: ${CUSTOM_VIDEO_CONFIG}"
  LT_ARGS+=(--customvideo_config "${CUSTOM_VIDEO_CONFIG}")
fi

(
  cd "${LIVETALKING_DIR}"
  exec "${PY_BIN}" "${LT_ARGS[@]}"
) >"${LT_LOG}" 2>&1 &
LT_PID=$!
PIDS+=("${LT_PID}")
log_info "Started LiveTalking (PID ${LT_PID}, avatar_id=${AVATAR_ID}, batch_size=${BATCH_SIZE}, max_session=${MAX_SESSION})"

# Wait for LiveTalking HTTP port to respond (up to 180s for MuseTalk FP16 warmup)
LT_TIMEOUT="${LIVETALKING_STARTUP_TIMEOUT:-180}"
LT_READY=0
for ((i = 1; i <= LT_TIMEOUT; i++)); do
  if ! kill -0 "${LT_PID}" >/dev/null 2>&1; then
    log_err "LiveTalking exited unexpectedly during startup. Last 40 lines of ${LT_LOG}:"
    tail -n 40 "${LT_LOG}" >&2 || true
    exit 1
  fi
  if curl -sS --max-time 2 -o /dev/null "http://127.0.0.1:${LIVETALKING_PORT}/" >/dev/null 2>&1; then
    LT_READY=1
    break
  fi
  sleep 1
done

if [ "${LT_READY}" -ne 1 ]; then
  log_err "Timed out waiting for LiveTalking on :${LIVETALKING_PORT} after ${LT_TIMEOUT}s. Last 40 lines of ${LT_LOG}:"
  tail -n 40 "${LT_LOG}" >&2 || true
  exit 1
fi
log_info "LiveTalking listening on http://127.0.0.1:${LIVETALKING_PORT}"

# ------------------------------------------------------------------------------
# 10. Public Exposure: Cloudflare Tunnels or Direct Vast.ai Ports
# ------------------------------------------------------------------------------
log_info "=== Step 8/8: Exposing endpoints (ENABLE_CLOUDFLARED=${ENABLE_CLOUDFLARED}) ==="

extract_trycloudflare_url() {
  local logfile="$1"
  local timeout="${2:-45}"
  local url=""
  for ((i = 1; i <= timeout; i++)); do
    url="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "${logfile}" 2>/dev/null | head -n 1 || true)"
    if [ -n "${url}" ]; then
      printf '%s\n' "${url}"
      return 0
    fi
    sleep 1
  done
  return 1
}

if [ "${ENABLE_CLOUDFLARED}" = "1" ]; then
  CLOUDFLARED_BIN="${CLOUDFLARED_BIN:-}"
  if [ -z "${CLOUDFLARED_BIN}" ]; then
    if command -v cloudflared >/dev/null 2>&1; then
      CLOUDFLARED_BIN="$(command -v cloudflared)"
    elif [ -w "/usr/local/bin" ]; then
      CLOUDFLARED_BIN="/usr/local/bin/cloudflared"
    else
      mkdir -p "${CACHE_DIR}/bin"
      CLOUDFLARED_BIN="${CACHE_DIR}/bin/cloudflared"
    fi
  fi

  if [ ! -x "${CLOUDFLARED_BIN}" ]; then
    log_info "Downloading cloudflared-linux-amd64 to ${CLOUDFLARED_BIN}..."
    curl -fsSL \
      "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
      -o "${CLOUDFLARED_BIN}"
    chmod +x "${CLOUDFLARED_BIN}"
  fi

  CF_LT_LOG="${LOG_DIR}/cloudflared_livetalking.log"
  CF_TTS_LOG="${LOG_DIR}/cloudflared_tts.log"
  : >"${CF_LT_LOG}"
  : >"${CF_TTS_LOG}"

  "${CLOUDFLARED_BIN}" tunnel --no-autoupdate --url "http://127.0.0.1:${LIVETALKING_PORT}" \
    >"${CF_LT_LOG}" 2>&1 &
  CF_LT_PID=$!
  PIDS+=("${CF_LT_PID}")

  "${CLOUDFLARED_BIN}" tunnel --no-autoupdate --url "http://127.0.0.1:${TTS_PORT}" \
    >"${CF_TTS_LOG}" 2>&1 &
  CF_TTS_PID=$!
  PIDS+=("${CF_TTS_PID}")

  PUBLIC_LT_URL="$(extract_trycloudflare_url "${CF_LT_LOG}" 45 || true)"
  PUBLIC_TTS_URL="$(extract_trycloudflare_url "${CF_TTS_LOG}" 45 || true)"

  if [ -z "${PUBLIC_LT_URL}" ] || [ -z "${PUBLIC_TTS_URL}" ]; then
    log_err "Failed to obtain Cloudflare Tunnel URLs. Check ${CF_LT_LOG} and ${CF_TTS_LOG}."
    exit 1
  fi

  cat <<EOF

================================================================================
 AI LIVESTREAM MVP — VAST.AI GPU SERVER READY (CLOUDFLARE TUNNELS)
================================================================================
 Paste these two URLs into your MacBook Web Control UI (http://127.0.0.1:8080)
 or .env file:

   COLAB_LIVETALKING_URL=${PUBLIC_LT_URL}
   COLAB_TTS_URL=${PUBLIC_TTS_URL}

 Logs:
   TTS Service : ${TTS_LOG}
   LiveTalking : ${LT_LOG}
   Tunnels     : ${CF_LT_LOG}, ${CF_TTS_LOG}

 Press Ctrl+C to stop all services cleanly.
================================================================================
EOF
else
  HOST_LABEL="${PUBLIC_HOST:-<VAST_PUBLIC_IP>}"
  EXT_LT_VAR="VAST_TCP_PORT_${LIVETALKING_PORT}"
  EXT_TTS_VAR="VAST_TCP_PORT_${TTS_PORT}"
  EXT_LT_PORT="${!EXT_LT_VAR:-${LIVETALKING_PORT}}"
  EXT_TTS_PORT="${!EXT_TTS_VAR:-${TTS_PORT}}"

  cat <<EOF

================================================================================
 AI LIVESTREAM MVP — VAST.AI GPU SERVER READY (DIRECT PORTS)
================================================================================
 Cloudflare Tunnel is disabled (ENABLE_CLOUDFLARED=0).
 Ensure ports ${LIVETALKING_PORT} and ${TTS_PORT} are mapped in your Vast.ai instance
 and paste these URLs into your MacBook Web Control UI (http://127.0.0.1:8080):

   COLAB_LIVETALKING_URL=http://${HOST_LABEL}:${EXT_LT_PORT}
   COLAB_TTS_URL=http://${HOST_LABEL}:${EXT_TTS_PORT}

 Logs:
   TTS Service : ${TTS_LOG}
   LiveTalking : ${LT_LOG}

 Press Ctrl+C to stop all services cleanly.
================================================================================
EOF
fi

# ------------------------------------------------------------------------------
# 11. Foreground Watchdog Loop
# ------------------------------------------------------------------------------
while true; do
  if ! kill -0 "${TTS_PID}" >/dev/null 2>&1; then
    log_err "TTS service (PID ${TTS_PID}) exited unexpectedly. Check ${TTS_LOG}."
    exit 1
  fi
  if ! kill -0 "${LT_PID}" >/dev/null 2>&1; then
    log_err "LiveTalking (PID ${LT_PID}) exited unexpectedly. Check ${LT_LOG}."
    exit 1
  fi
  if [ "${ENABLE_CLOUDFLARED}" = "1" ]; then
    if ! kill -0 "${CF_LT_PID}" >/dev/null 2>&1 || ! kill -0 "${CF_TTS_PID}" >/dev/null 2>&1; then
      log_err "A cloudflared tunnel process exited unexpectedly. Check ${LOG_DIR}/cloudflared_*.log."
      exit 1
    fi
  fi
  sleep 30
  log_info "Heartbeat | GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader)"
done
