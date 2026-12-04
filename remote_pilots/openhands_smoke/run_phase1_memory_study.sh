#!/usr/bin/env bash
set -euo pipefail
QWEN7B_DIR="${QWEN7B_DIR:-/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}"
QWEN32B_DIR="${QWEN32B_DIR:-vendor/models/Qwen2.5-32B-Instruct-AWQ}"
PHASE1_OUT="${PHASE1_OUT:-out/phase1_memory_study_v1}"
VLLM_BIN="${VLLM_BIN:-vendor/.venv-vllm/bin/vllm}"

python -m segmenter.phase1_memory_study validate
python -u -m segmenter.phase1_memory_study preflight --model-path "$QWEN7B_DIR" --out "$PHASE1_OUT"
python -u -m segmenter.phase1_memory_study run --model-path "$QWEN7B_DIR" --out "$PHASE1_OUT"
# Optional upper-capacity reference, never required to run experiments 1-3.
if [ "${PHASE1_RUN_32B:-0}" = "1" ]; then
  python -u -m segmenter.phase1_memory_study preflight --model-tag qwen32b --model-path "$QWEN32B_DIR" --out "$PHASE1_OUT"
  python -u -m segmenter.phase1_memory_study run --model-tag qwen32b --model-path "$QWEN32B_DIR" --vllm "$VLLM_BIN" --out "$PHASE1_OUT"
fi
python -m segmenter.phase1_memory_study report --out "$PHASE1_OUT"
python -m scripts.render_phase1_memory_report --out "$PHASE1_OUT"
