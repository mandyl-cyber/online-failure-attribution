# Neutral-ID long SWE alert review pool

76 task-ID-disjoint trajectories; 11,020 complete action–observation pairs.
25 calibration / 26 selection / 25 locked tasks. All 932 nonlocked checkpoints
are **UNREVIEWED**, not alert negatives. Previously reviewed N002 is excluded.

The pool combines the two frozen external cohorts. Task-derived opaque B IDs
and sorted public order remove the old cohort/order hint. Parent mappings and
terminal outcomes are administrative material, not review inputs. This is a
workflow boundary, not cryptographic secrecy; independent reviewers must receive
only prefix packets, without these mappings or prior outcomes.

```bash
python -m segmenter.alert_annotation_pilot validate --inputs pilot/failure_alert_eval_blind_v1
python -m segmenter.alert_annotation_pilot replay --inputs pilot/failure_alert_eval_blind_v1 --out out/failure_alert_eval_blind_v1
```

These are source-prefix checks, without memory generation or a Verifier call.
No GPU or source-shard downloads are needed. See [review guide](LABELING_GUIDE.md)
and the [execution report](../../docs/ALERT_SUCCESS_ENRICHMENT_AND_BLIND_POOL_2026-12-04.md).
Rebuilding uses `python -m scripts.build_blind_alert_pool --out <fresh-directory>`;
it validates frozen parents and excludes tasks with any existing reviewed entry.
Changes to parent review coverage intentionally change future pool membership.
