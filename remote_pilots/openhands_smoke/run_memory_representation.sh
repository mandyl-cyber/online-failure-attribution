#!/usr/bin/env bash
# Run from repository root. Uses a local base model, not a serving endpoint.
set -euo pipefail
: "${QWEN7B_DIR:?Set QWEN7B_DIR to the local Qwen2.5-7B-Instruct snapshot}"
MEMORY_PILOT_OUT="${MEMORY_PILOT_OUT:-out/memory_representation_long_swe_v2}"
python -m segmenter.memory_representation_pilot validate
python -u -m segmenter.memory_representation_pilot preflight --model-path "$QWEN7B_DIR" --out "$MEMORY_PILOT_OUT"
python -u -m segmenter.memory_representation_pilot run --model-path "$QWEN7B_DIR" --out "$MEMORY_PILOT_OUT"
python -m segmenter.memory_representation_pilot summarize --out "$MEMORY_PILOT_OUT"
