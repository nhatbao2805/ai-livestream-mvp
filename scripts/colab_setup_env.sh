#!/usr/bin/env bash
# ==============================================================================
# Google Colab T4 Python 3.10 Environment Setup for AI Livestream MVP
# ==============================================================================
# Google Colab's default runtime is Python 3.13 + torch 2.14.x+cu130, which
# breaks OpenMMLab (openmim / mmcv<2.2.0 has no prebuilt wheels for py313).
#
# This script provisions an isolated, idempotent Python 3.10 + PyTorch 2.1.2
# (cu121) + prebuilt mmcv 2.1.0 environment via micromamba at:
#   /content/envs/livetalking
# ==============================================================================

set -euo pipefail

ENV_DIR="${LIVETALKING_ENV_DIR:-/content/envs/livetalking}"
PY_BIN="${ENV_DIR}/bin/python"
MICROMAMBA_BIN="/usr/local/bin/micromamba"
MVP_DIR="${MVP_DIR:-/content/ai-livestream-mvp}"
AVATAR_REQ="${MVP_DIR}/avatar/requirements-avatar.txt"
VOICE_REQ="${MVP_DIR}/requirements-voice.txt"

echo "[1/6] Installing system packages (ffmpeg, espeak-ng, curl, bzip2)..."
apt-get update -qq
apt-get install -y -qq ffmpeg espeak-ng curl bzip2

echo "[2/6] Ensuring micromamba binary at ${MICROMAMBA_BIN}..."
if [ ! -x "${MICROMAMBA_BIN}" ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba
  chmod +x "${MICROMAMBA_BIN}"
  echo "[OK] Installed micromamba: $("${MICROMAMBA_BIN}" --version)"
else
  echo "[SKIP] micromamba already installed: $("${MICROMAMBA_BIN}" --version)"
fi

echo "[3/6] Provisioning Python 3.10 environment at ${ENV_DIR}..."
if [ ! -x "${PY_BIN}" ]; then
  mkdir -p "$(dirname "${ENV_DIR}")"
  "${MICROMAMBA_BIN}" create -y -p "${ENV_DIR}" python=3.10 pip -c conda-forge
  echo "[OK] Created Python 3.10 env at ${ENV_DIR}"
else
  echo "[SKIP] Existing Python env found: $("${PY_BIN}" --version)"
fi

echo "[4/6] Installing PyTorch 2.1.2+cu121 & OpenMMLab prebuilt wheels..."
"${PY_BIN}" -m pip install -q --no-cache-dir -U pip wheel "setuptools<70" cython "numpy>=1.24.0,<2.0.0"

"${PY_BIN}" -m pip install -q --no-cache-dir \
  torch==2.1.2 \
  torchvision==0.16.2 \
  torchaudio==2.1.2 \
  --index-url https://download.pytorch.org/whl/cu121

"${PY_BIN}" -m pip install -q --no-cache-dir openmim mmengine==0.10.4
"${PY_BIN}" -m pip install -q --no-cache-dir --no-build-isolation \
  mmcv==2.1.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
"${PY_BIN}" -m pip install -q --no-cache-dir --no-build-isolation \
  mmdet==3.2.0 \
  mmpose==1.3.2

echo "[5/6] Installing remaining avatar & voice dependencies (numpy<2.0, pinned torch/mmcv)..."
FILTERED_AVATAR_REQ="/tmp/requirements-avatar-filtered.txt"
CONSTRAINTS_FILE="/tmp/colab-livetalking-constraints.txt"

cat > "${CONSTRAINTS_FILE}" <<'EOF'
setuptools<70
numpy>=1.24.0,<2.0.0
torch==2.1.2
torchvision==0.16.2
torchaudio==2.1.2
mmengine==0.10.4
mmcv==2.1.0
mmdet==3.2.0
mmpose==1.3.2
EOF

if [ -f "${AVATAR_REQ}" ]; then
  grep -Ev '^[[:space:]]*(#|$|openmim|mmengine|mmcv|mmdet|mmpose)' "${AVATAR_REQ}" > "${FILTERED_AVATAR_REQ}"
  "${PY_BIN}" -m pip install -q --no-cache-dir -c "${CONSTRAINTS_FILE}" -r "${FILTERED_AVATAR_REQ}"
else
  echo "[WARN] Avatar requirements file not found at ${AVATAR_REQ}; skipping."
fi

if [ -f "${VOICE_REQ}" ]; then
  "${PY_BIN}" -m pip install -q --no-cache-dir -c "${CONSTRAINTS_FILE}" -r "${VOICE_REQ}" "numpy>=1.24.0,<2.0.0"
else
  echo "[WARN] Voice requirements file not found at ${VOICE_REQ}; skipping."
fi

echo "[6/6] Verifying imports inside ${PY_BIN}..."
"${PY_BIN}" -c "import torch, mmcv, mmdet, mmpose, aiortc, diffusers, transformers, vieneu; print('CUDA:', torch.cuda.is_available(), 'mmcv:', mmcv.__version__)"
echo "[DONE] Colab Python 3.10 environment ready at ${ENV_DIR}"
