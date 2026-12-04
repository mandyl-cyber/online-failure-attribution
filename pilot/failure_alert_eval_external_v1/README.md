# External long SWE source candidates

60 task-ID-disjoint trajectories, 9,066 complete action-observation pairs,
83–390 pairs per trajectory. calibration / selection / locked_test have 20 each.
All alert references are **pending**, not inferred from terminal outcomes.

```bash
python -m segmenter.alert_annotation_pilot validate --inputs pilot/failure_alert_eval_external_v1
python -m segmenter.alert_annotation_pilot replay --inputs pilot/failure_alert_eval_external_v1 --out out/failure_alert_eval_external_v1
```

The committed sources suffice for these checks; neither a GPU nor Parquet download
is required. Rebuilding/auditing original extraction uses `pyarrow` and one pinned
89,182,938-byte source shard:

```bash
python -m scripts.prepare_external_swe_alert_source --audit-only
```

See [PROVENANCE.md](PROVENANCE.md) and [LABELING_GUIDE.md](LABELING_GUIDE.md).
This pack is a source-acquisition pilot, not a validated alarm benchmark. Only 7
selected runs have successful terminal metadata. A successful run is not thereby
known safe, and a failed run is not thereby an alert positive.
