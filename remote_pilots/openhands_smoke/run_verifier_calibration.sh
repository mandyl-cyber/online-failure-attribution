#!/usr/bin/env bash
# Sequential model processes ensure that the 7B releases VRAM before 32B starts.
set -euo pipefail
QWEN7B_DIR="${QWEN7B_DIR:-/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}"
QWEN32B_DIR="${QWEN32B_DIR:-vendor/models/Qwen2.5-32B-Instruct-AWQ}"
CALIBRATION_OUT="${CALIBRATION_OUT:-out/verifier_calibration_v1}"
VLLM_BIN="${VLLM_BIN:-vendor/.venv-vllm/bin/vllm}"

python -m segmenter.verifier_calibration validate
python -u -m segmenter.verifier_calibration preflight --model-tag qwen7b --model-path "$QWEN7B_DIR" --out "$CALIBRATION_OUT"
python -u -m segmenter.verifier_calibration preflight --model-tag qwen32b --model-path "$QWEN32B_DIR" --out "$CALIBRATION_OUT"
python -u -m segmenter.verifier_calibration run --model-tag qwen7b --model-path "$QWEN7B_DIR" --out "$CALIBRATION_OUT"
python -u -m segmenter.verifier_calibration run --model-tag qwen32b --model-path "$QWEN32B_DIR" --vllm "$VLLM_BIN" --out "$CALIBRATION_OUT"
python -m segmenter.verifier_calibration report --out "$CALIBRATION_OUT"
