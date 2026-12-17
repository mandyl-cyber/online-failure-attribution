#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo "Usage: bash $0 TOKENIZER_JSON OUT_DIRECTORY [CASE ...]" >&2
  exit 2
fi
tokenizer="$1"
out="$2"
shift 2
if [[ $# == 0 ]]; then
  set -- A026 A019 A037
fi
source_root=pilot/swe_verification_annotation_v1/source/pilot
for case in "$@"; do
  run="$out/$case"
  mkdir -p "$run"
  common=(
    "$source_root/$case/steps.jsonl" --normalized-task "$source_root/$case/task.json"
    --tokenizer "$tokenizer" --model qwen-local --port 30001 --replay-step-delay 5
  )
  for arm in recent_raw ordinary_summary taxonomy_memory selective_memory; do
    python -u -m scripts.run_swe_live_memory_pilot "${common[@]}" --arm "$arm" --out "$run/$arm.jsonl"
  done
  comparison=(
    --recent-raw "$run/recent_raw.jsonl" --ordinary-summary "$run/ordinary_summary.jsonl"
    --taxonomy-memory "$run/taxonomy_memory.jsonl" --selective-memory "$run/selective_memory.jsonl"
    --out "$run/comparison"
  )
  python -m scripts.compare_swe_live_memory_arms "${comparison[@]}"
done
