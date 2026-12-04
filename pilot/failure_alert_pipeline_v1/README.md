# Current-failure alert pipeline: first executable pilot

17 AI-reviewed checkpoints, 102 requests, six memory controls. Four neutral-ID
calibration runs are sampled at steps 8/32/64/80; an additional previously known
55-step A001 case checks detection of a contradicted completion claim. The latter
is a separate mechanism stratum, not a randomly sampled long-run positive.

References: 13 NO_FAILURE, 3 UNCERTAIN, 1 FAILURE. These are single-AI development
judgments, with excerpt-based review noted per row, not independently adjudicated
gold. Unproductive setup loops are not relabeled failure just to create positives.
The observed-prefix samples include no source terminal outcome or decisive-error
annotation. No intervention recommendation is requested from the Verifier.

## Run without GPU

```bash
python -m unittest tests.test_failure_alert_experiment
python -m segmenter.failure_alert_experiment validate
python -m segmenter.failure_alert_experiment baselines --out out/failure_alert_pipeline_baselines_v1
```

The two local baselines are always-no-alarm and recent-tool-error detection. They
read the same recent observations for every arm; their identical arm scores are
intentional. They test the detection policy and scoring, not memory effectiveness.

## Remote Qwen 7B run

Activate the existing `agentforesight` environment; no API service is required.
The existing torch/transformers/bitsandbytes installation and Qwen 7B base weights
are used directly, with NF4 and finite-label greedy generation. No adapter loads.

```bash
cd ~/online-failure-attribution
git pull --ff-only
conda activate agentforesight
bash remote_pilots/openhands_smoke/run_failure_alert_pipeline.sh
```

Optional environment overrides: `QWEN7B_DIR` and `ALERT_OUT`. Default result path:
`out/failure_alert_pipeline_7b_v1/`. The first 12 requests are technical smoke;
the next command resumes to all 102. Rerunning the script reuses valid saved
receipts. A failed receipt stops subsequent spending until inspected; use a fresh
output directory after resolving the cause rather than deleting failed evidence.

Return that output directory, especially `summary.json`, `results.jsonl`,
`scored_predictions.jsonl`, `identity.json` and `preflight.json`.

## What is controlled

All five structured arms use the same recency-selected, source-backed action and
observation excerpts. Only serialization, functional grouping or object indexing
changes. A raw recent-history suffix is the sixth practical baseline. The latest
eight records are a common detailed region. Historical budget: 3,072 tokens; full
context cap: 12,288 tokens, explicitly selected for this new pilot. Operating
context and task are not silently truncated. Plan updates preserve each item's
status/title to avoid losing middle completion claims in a whole-JSON excerpt.

This first pilot uses extractive cards. It does not yet implement semantic
subgoal annotation, learned summaries or semantic dependency edges. These remain
the next two controls in the full eight-condition plan, not substitutes silently
named as those methods. Frozen requests are independent of scoring-only labels.

## Score interpretation

Primary task: detect a current evidenced task-level failure. Reproducing the
original bug and recoverable attempted-command errors are not automatically
positive. Model UNCERTAIN/failed/missing outputs publish no alarm. They become FN
on positive references; coverage is reported separately. Reference UNCERTAIN is
excluded from binary scoring and counted explicitly. Per-task and per-stratum
tables keep the known mechanism positive apart from the neutral samples.

Only one positive is present in this smoke/development batch, so it is useful
for testing the pipeline and examining false alarms; it cannot rank memory
structures reliably. The full 76-task evaluation is the next scale-up.
