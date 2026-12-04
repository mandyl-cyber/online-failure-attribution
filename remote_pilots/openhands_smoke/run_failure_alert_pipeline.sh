#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL_PATH="${QWEN7B_DIR:-/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28}"
OUT="${ALERT_OUT:-out/failure_alert_pipeline_7b_v1}"
python -m unittest tests.test_failure_alert_experiment
python -u -m segmenter.failure_alert_experiment preflight --model-path "$MODEL_PATH" --out "$OUT"
# First twelve requests are a technical smoke, not semantic selection. The same
# output directory resumes these requests in the full run without recomputing.
python -u -m segmenter.failure_alert_experiment run --model-path "$MODEL_PATH" --out "$OUT" --limit 12
python -u -m segmenter.failure_alert_experiment run --model-path "$MODEL_PATH" --out "$OUT"
python -m segmenter.failure_alert_experiment score --out "$OUT"
