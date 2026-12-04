#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
QWEN7B_DIR="${QWEN7B_DIR:-/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}"
CONSTRAINED_OUT="${CONSTRAINED_OUT:-out/phase1_7b_constrained_v2}"
mkdir -p "$CONSTRAINED_OUT"
python -u -m segmenter.phase1_7b_constrained validate
python -u -m segmenter.phase1_7b_constrained preflight --model-path "$QWEN7B_DIR" --out "$CONSTRAINED_OUT"
python -u -m segmenter.phase1_7b_constrained smoke --model-path "$QWEN7B_DIR" --out "$CONSTRAINED_OUT"
python -u -m segmenter.phase1_7b_constrained run --model-path "$QWEN7B_DIR" --out "$CONSTRAINED_OUT"
echo "Return directory: $CONSTRAINED_OUT"
