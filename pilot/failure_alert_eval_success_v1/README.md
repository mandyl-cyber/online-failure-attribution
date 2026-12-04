# Successful-terminal long SWE source enrichment

17 distinct tasks; 2,046 completed action–observation pairs, 82–206 per run.
Splits: 6 calibration, 6 selection, 5 locked. The requested 24 new tasks were
not reached within the three-shard download bound. **Terminal success is not a
benign annotation.** All alarm references remain pending.

This directory name reveals the sampling outcome. Do not use it directly for
independent alert review. Use the [neutral mixed pool](../failure_alert_eval_blind_v1/README.md).

```bash
python -m segmenter.alert_annotation_pilot validate --inputs pilot/failure_alert_eval_success_v1
python -m segmenter.alert_annotation_pilot replay --inputs pilot/failure_alert_eval_success_v1 --out out/failure_alert_eval_success_v1
```

These checks use committed snapshots, without a GPU or network. Source round-trip
audit additionally requires `pyarrow` and three pinned Parquet files:

```bash
python -m scripts.prepare_swe_success_enrichment --audit-only
```

See [provenance](PROVENANCE.md), [review restrictions](LABELING_GUIDE.md), and
the [execution report](../../docs/ALERT_SUCCESS_ENRICHMENT_AND_BLIND_POOL_2026-12-04.md).
