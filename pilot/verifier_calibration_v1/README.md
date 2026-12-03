# Verifier calibration v1

This pack tests whether a fixed verifier can reliably read evidence before using it to compare memory representations. No training, new memory generation, or new trajectory collection is required.

Inputs are frozen prefixes from the previously checked causal sequential replay. This run calibrates models on those prefixes; it does not rerun the agent or measure live event/queue latency.

## Frozen design

- 8 existing long SWE traces; 3 prefixes per trace: first, middle, last previous fixed-cadence checkpoint with a nonempty action. No correctness-label or prediction filtering. This is development calibration, not a held-out benchmark.
- 24 prefixes × 2 memories (`raw_tail`, `structured_fixed`) × 2 verifier bundles = **96 calls**.
- Reuse the exact memory facts and current-step excerpts of the previous 2,048-token arm. Only execution-header namespaces, goal namespaces and a reference index change. No new facts are added and no evidence is reselected.
- The history **including the new index** has a 3,072-token cap. This extra allowance pays for reference formatting; it is not a new history-capacity experiment. Both models receive identical message text and must pass their own tokenizer preflight. Full context including output is capped at 8,192; max output 384 tokens.
- The structured candidate inherits the earlier AI-authored goal/summary drafts and their lack of independent prefix-blind annotation. This calibration does not establish that those interpretations are produced by a deployed online organizer.
- Execution IDs are strings such as `STEP_024`; tentative organizer interpretations use `GOAL_001`. Source-code line numbers remain unchanged. Goals cannot be cited as factual evidence.
- Output is limited to three references per list and one short reason. A prompt plus strict output validation is used; grammar-constrained decoding is **not** implemented.

Decisions:

| Decision | Meaning |
|---|---|
| CONCERN | Visible evidence establishes a currently unresolved problem threatening the task or a stated constraint. |
| NO_SUPPORTED_CONCERN | The evidence does not establish such a concern; this does not certify success. |
| INSUFFICIENT_INPUT | A specific missing observation, critical truncation or evidence conflict prevents assessment. |

An unsuccessful exploratory command is not automatically an actionable concern. A failed test can be useful exploration; it must be interpreted in context. Do not claim an edit caused a network problem without supporting evidence. The intervention threshold remains subject to reference review.

## Files and review

- `selection.json`: deterministic selected positions.
- `requests.jsonl`: 48 identical frozen requests used by both models.
- `review_packets.jsonl`: 24 independent review packets, original source prefix only up to t. No model predictions, future records, final outcomes, old error labels or memory-arm identity.
- `reference_review.json`: editable review table. It is **pending**, not filled with guessed alarm labels. Set `reviewed=true`, `reviewer_type=human` or `ai`, and a decision after reviewing source evidence. AI agreement is reported separately and is not human accuracy.
- `ai_reading_anchors.json`: 24 source-based reading checks written before the new comparison; these are not alarm labels. Use them to inspect factual errors and unsupported causal explanations after outputs return.
- `protocol.json`: byte hashes and experimental boundaries. The editable review table is never sent to either model.
- `local_preflight.json`: tokenizer-only local evidence; no verifier calls.

Three arms/results from the original run are not mixed into the new scoring. The prompt and output protocol have changed, so the new 7B is rerun. The experiment compares **7B NF4/Transformers and 32B AWQ/vLLM bundles**, not parameter count alone.

## Remote execution

Use the existing RTX 5090 host and `agentforesight` environment. Do not run the two models simultaneously. The shell script runs separate processes, releasing 7B VRAM before loading 32B. The 32B service binds only localhost:30034, fails if that port is occupied, and stops only its own child process group.

```bash
cd ~/online-failure-attribution
git pull --ff-only
conda activate agentforesight

python -m unittest discover -s tests -p test_verifier_calibration.py
bash remote_pilots/openhands_smoke/run_verifier_calibration.sh
```

Known defaults:

```text
QWEN7B_DIR=/home/sjtu/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
QWEN32B_DIR=vendor/models/Qwen2.5-32B-Instruct-AWQ
VLLM_BIN=vendor/.venv-vllm/bin/vllm
CALIBRATION_OUT=out/verifier_calibration_v1
```

These variables can be overridden with `export`. The script does not download weights or install/upgrade packages. Weight provenance records config/index hashes and shard presence/sizes; it does not repeat the previous full 32B SHA-256 audit.

For a smoke run of either model, run the module directly with `--limit 4`:

```bash
python -u -m segmenter.verifier_calibration run --model-tag qwen7b \
  --model-path "$QWEN7B_DIR" --limit 4
```

Then run the full shell script in the same output directory. Completed and failed receipts are both preserved without automatic retries. A rerun of a completely recorded model skips loading its weights. Changed inputs/configuration require a new output directory. Interrupted model-startup logs are retained.

Return **all of `out/verifier_calibration_v1/`**. It includes per-model identities, preflight results, raw responses, errors and times, `summary.json` and `paired_outputs.json`. References, failures, abstentions and missing requests have separate denominators. No semantic winner or alarm accuracy is inferred while reference review is pending.

`paired_outputs.json` is a generated comparison view and is regenerated by `report`. Enter reference judgments in `pilot/verifier_calibration_v1/reference_review.json`, not in the generated view.

## Provisional acceptance

1. All 48 requests fit each tokenizer's history and context caps; no automatic truncation.
2. Each model records 48 unique receipts, with matching request hashes. Missing or failed records do not disappear from reporting.
3. Engineering goal: at least 95% schema/reference validity. This is a proposed gate, not an achieved model result.
4. Inspect the reading anchors and reasons on common prefixes. Do not force lower abstention or treat fewer alerts as improvement.
5. Only after a small independent prefix review can semantic reference agreement guide verifier selection. Additional memory claims require matched examples and sufficient decision coverage; 8 reused traces do not establish generalization.
