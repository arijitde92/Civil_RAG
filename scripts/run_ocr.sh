#!/usr/bin/env bash
# Run 02_ocr_scanned.py inside the isolated OCR env.
# If the system lacks libgomp.so.1 (minimal WSL images), preload the copy that
# ships inside the main env's torch wheel. Proper fix: sudo apt-get install libgomp1
set -euo pipefail
cd "$(dirname "$0")/.."
# Fetch PP-Structure models from the HuggingFace mirror and skip the slow
# connectivity probe (it can stall for many minutes on some networks).
export PADDLE_PDX_MODEL_SOURCE="${PADDLE_PDX_MODEL_SOURCE:-huggingface}"
# Connectivity probe left enabled (set to True to skip it). It stalled for many
# minutes on the original build machine; if fetching hangs before the first
# page, that probe is the first thing to suspect.
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-False}"
if ! ldconfig -p 2>/dev/null | grep -q 'libgomp\.so\.1'; then
  TORCH_GOMP="$(ls .venv/lib/python3*/site-packages/torch/lib/libgomp.so.1 2>/dev/null | head -1 || true)"
  if [ -n "${TORCH_GOMP}" ]; then
    export LD_PRELOAD="${PWD}/${TORCH_GOMP}"
  fi
fi
exec uv run --project envs/ocr --no-sync python scripts/02_ocr_scanned.py "$@"
