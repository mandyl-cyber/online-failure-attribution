# Failure alert evaluation preparation — supplementary tier

30 task-disjoint SWE trajectories, 1,826 normalized native records. Each trace is
50–79 records; this is explicitly supplementary, not the original >=80 target.
calibration / selection / locked_test contain 10 trajectories each. Terminal
outcomes are administrative metadata, not alert references.

```bash
python -m unittest tests.test_alert_annotation_pilot
python -m segmenter.alert_annotation_pilot validate --inputs pilot/failure_alert_eval_supplement_v1
python -m segmenter.alert_annotation_pilot replay --inputs pilot/failure_alert_eval_supplement_v1 --out out/failure_alert_eval_supplement_v1
```

165 non-locked checkpoints have source-prefix replay checks. No Qwen inference,
memory training or alert accuracy evaluation has been performed. Blank forms
remain unreviewed; one separate AI-only trace review now covers seven checkpoints
(six CONTINUE and one WARN), leaving 158 non-locked checkpoints pending. This is
not human gold or a full benign-trajectory certification.

See [LABELING_GUIDE.md](LABELING_GUIDE.md). Frozen source/admin files are hashed;
editable reviews and AI drafts are not mistaken for frozen reference gold.
