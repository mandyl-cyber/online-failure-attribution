#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash $0 EVENTS TOKENIZER_JSON OUT_DIRECTORY" >&2
  exit 2
fi
events="$1"
tokenizer="$2"
out="$3"
mkdir -p "$out"
common=(
  "$events" --tokenizer "$tokenizer"
  --model qwen-local --port 30001 --idle 5 --replay-step-delay 5
)
for arm in recent_raw ordinary_summary taxonomy_memory; do
  python -u -m scripts.run_swe_live_memory_pilot "${common[@]}" --arm "$arm" --out "$out/$arm.jsonl"
done
comparison=(
  --recent-raw "$out/recent_raw.jsonl"
  --ordinary-summary "$out/ordinary_summary.jsonl"
  --taxonomy-memory "$out/taxonomy_memory.jsonl"
  --out "$out/comparison"
)
python -m scripts.compare_swe_live_memory_arms "${comparison[@]}"
