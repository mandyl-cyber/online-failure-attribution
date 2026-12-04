#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
QWEN7B_DIR="${QWEN7B_DIR:-/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}"
FOLLOWUP_OUT="${FOLLOWUP_OUT:-out/phase1_7b_followup_v1}"
mkdir -p "$FOLLOWUP_OUT"
python -u -m segmenter.phase1_7b_followup validate
python -u -m scripts.replay_action_effect_memory --model-path "$QWEN7B_DIR" --out "$FOLLOWUP_OUT/engineering_replay"
python -u -m segmenter.phase1_7b_followup preflight --model-path "$QWEN7B_DIR" --out "$FOLLOWUP_OUT"
python -u -m segmenter.phase1_7b_followup run --model-path "$QWEN7B_DIR" --out "$FOLLOWUP_OUT"
python -u -m segmenter.phase1_7b_followup report --out "$FOLLOWUP_OUT"
echo "Return directory: $FOLLOWUP_OUT"
