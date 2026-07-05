#!/usr/bin/env bash
set -euo pipefail

# AlterEcho Phase 1 — model downloader
# Downloads the VITS-EVO zero-shot ONNX model and the English DeepPhonemizer checkpoint.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}/models"

mkdir -p "${MODELS_DIR}"

VITS_MODEL_URL="https://drive.google.com/uc?id=1pzLZCm2rr9kdS6GSBlOckFdE2pdQTL3W"
VITS_MODEL_OUT="${MODELS_DIR}/vits-evo-zero-shot-v1.onnx"

PHONEMIZER_URL="https://public-asai-dl-models.s3.eu-central-1.amazonaws.com/DeepPhonemizer/en_us_cmudict_ipa_forward.pt"
PHONEMIZER_OUT="${MODELS_DIR}/en_us_cmudict_ipa_forward.pt"

echo "=== AlterEcho model setup ==="

# Ensure gdown is available for Google Drive downloads
if ! command -v gdown &> /dev/null; then
    echo "Installing gdown..."
    pip install gdown
fi

# Download VITS-EVO ONNX model
if [ -f "${VITS_MODEL_OUT}" ]; then
    echo "VITS-EVO model already exists: ${VITS_MODEL_OUT}"
else
    echo "Downloading VITS-EVO zero-shot model..."
    gdown "${VITS_MODEL_URL}" -O "${VITS_MODEL_OUT}"
fi

# Download DeepPhonemizer checkpoint
download_phonemizer() {
    echo "Downloading English phonemizer checkpoint..."
    if command -v wget &> /dev/null; then
        if wget "${PHONEMIZER_URL}" -O "${PHONEMIZER_OUT}"; then
            return 0
        fi
        echo "Standard wget failed; retrying without certificate check..."
        wget --no-check-certificate --tries=5 --timeout=60 "${PHONEMIZER_URL}" -O "${PHONEMIZER_OUT}"
    elif command -v curl &> /dev/null; then
        curl -L --retry 5 --max-time 60 "${PHONEMIZER_URL}" -o "${PHONEMIZER_OUT}"
    else
        echo "ERROR: Neither wget nor curl is available. Please install one of them."
        return 1
    fi
}

if [ -f "${PHONEMIZER_OUT}" ]; then
    echo "Phonemizer checkpoint already exists: ${PHONEMIZER_OUT}"
else
    download_phonemizer
fi

echo ""
echo "=== Done ==="
echo "Models are in: ${MODELS_DIR}"
ls -lh "${MODELS_DIR}"
