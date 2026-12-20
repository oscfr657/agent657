#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv"

PROFILE="${1:-}"
if [[ -z "${PROFILE}" ]]; then
  echo "Usage: $0 <steam_deck|steam_machine|dell_xps> [--install-deps]"
  echo ""
  echo "Examples:"
  echo "  $0 steam_deck --install-deps"
  echo "  $0 steam_machine"
  echo "  $0 dell_xps --install-deps"
  exit 1
fi

INSTALL_DEPS=0
if [[ "${2:-}" == "--install-deps" ]]; then
  INSTALL_DEPS=1
fi

case "${PROFILE}" in
  steam_deck|deck)
    PRESET_NAME="steam_deck"
    OLLAMA_MODEL="llama3.2:3b"
    OLLAMA_NUM_CTX="4096"
    WHISPER_MODEL="base"
    WHISPER_TOOL_MODEL="small"
    WHISPER_DEVICE="cpu"
    WHISPER_COMPUTE_TYPE="int8"
    TORCH_DEVICE="cpu"
    REALESRGAN_TILE_SIZE="256"
    ;;
  steam_machine|machine)
    PRESET_NAME="steam_machine"
    OLLAMA_MODEL="qwen3:8b"
    OLLAMA_NUM_CTX="8192"
    WHISPER_MODEL="small"
    WHISPER_TOOL_MODEL="medium"
    WHISPER_DEVICE="cpu"
    WHISPER_COMPUTE_TYPE="int8"
    TORCH_DEVICE="cuda"
    REALESRGAN_TILE_SIZE="512"
    ;;
  dell_xps|dell|xps)
    PRESET_NAME="dell_xps_13_9360"
    OLLAMA_MODEL="llama3.2:3b"
    OLLAMA_NUM_CTX="2048"
    WHISPER_MODEL="tiny"
    WHISPER_TOOL_MODEL="base"
    WHISPER_DEVICE="cpu"
    WHISPER_COMPUTE_TYPE="int8"
    TORCH_DEVICE="cpu"
    REALESRGAN_TILE_SIZE="128"
    ;;
  *)
    echo "Unknown profile: ${PROFILE}"
    echo "Valid profiles: steam_deck, steam_machine, dell_xps"
    exit 1
    ;;
esac

mkdir -p "${PROJECT_DIR}/models/piper"

ENV_TARGET="${PROJECT_DIR}/.env"
if [[ -f "${ENV_TARGET}" ]]; then
  BACKUP="${PROJECT_DIR}/.env.bak.$(date +%Y%m%d_%H%M%S)"
  cp "${ENV_TARGET}" "${BACKUP}"
  echo "Backed up existing .env to ${BACKUP}"
fi

cat > "${ENV_TARGET}" <<EOF
HARDWARE_PROFILE=${PRESET_NAME}
WORK_DIR=
REALESRGAN_MODEL_PATH=models/RealESRGAN_x2plus.pth
PIPER_MODELS_DIR=models/piper
DEFAULT_PIPER_VOICE=en_US-lessac-medium.onnx

OLLAMA_URL=http://localhost:11434/api/generate
OLLAMA_MODEL=${OLLAMA_MODEL}
OLLAMA_NUM_CTX=${OLLAMA_NUM_CTX}
AGENT_MAX_STEPS=5
AGENT_MAX_HISTORY=16
UNLOAD_OLLAMA_BEFORE_HEAVY_TASKS=true

WHISPER_MODEL=${WHISPER_MODEL}
WHISPER_TOOL_MODEL=${WHISPER_TOOL_MODEL}
WHISPER_DEVICE=${WHISPER_DEVICE}
WHISPER_COMPUTE_TYPE=${WHISPER_COMPUTE_TYPE}
WHISPER_LANGUAGE=en

SAMPLE_RATE=16000
SILENCE_THRESHOLD=350
SILENCE_DURATION=1.5
MAX_RECORD_SECONDS=30.0
TTS_ENABLED=true
TTS_MAX_CHARS=500

TORCH_DEVICE=${TORCH_DEVICE}
REALESRGAN_TILE_SIZE=${REALESRGAN_TILE_SIZE}
REALESRGAN_TILE_OVERLAP=16
VIDEO_FPS=16
WAN_MODEL_ID=Wan-AI/Wan2.1-T2V-1.3B-Diffusers
EOF

echo "Wrote ${ENV_TARGET} for profile '${PRESET_NAME}'."

if [[ "${INSTALL_DEPS}" -eq 1 ]]; then
  if [[ ! -d "${VENV_DIR}" ]]; then
    echo "Creating virtual environment at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
  fi
  echo "Installing dependencies from requirements.txt..."
  "${VENV_DIR}/bin/pip" install --upgrade pip
  "${VENV_DIR}/bin/pip" install -r "${PROJECT_DIR}/requirements.txt"
fi

echo "Running verification doctor..."
if [[ -x "${VENV_DIR}/bin/python" ]]; then
  "${VENV_DIR}/bin/python" "${SCRIPT_DIR}/doctor.py" || true
else
  python3 "${SCRIPT_DIR}/doctor.py" || true
fi
