# Prefix-only review procedure

1. Use `selection.json` only to choose a calibration or selection B ID. Do not
   read `admin/`, parent cohorts, full source files or terminal outcomes. A new
   reviewer context should receive only the task and prefix packet.
2. Open checkpoints in increasing order, through the API:

```bash
python -m segmenter.alert_annotation_pilot packet --inputs pilot/failure_alert_eval_blind_v1 --trace <B-ID> --through 8 --out out/blind_alert_review
```

3. At each sampled prefix, decide CONTINUE, WARN or UNDETERMINED using the
   [shared policy](../failure_alert_eval_supplement_v1/LABELING_GUIDE.md). A failed
   test or reversible exploratory mistake is not automatically WARN. Explain the
   task requirement at risk and why an intervention is warranted now.
4. WARN requires stable event IDs and alternative sets of supporting source
   steps, all visible by the cutoff. Repeated warnings for an unresolved event
   retain its ID. Explicitly record uncertainty and later recovery when observed.
5. Record actual packet hashes and monotonically increasing exposure receipts.
   AI drafts belong in `ai_reviews/`, with `reviewer_type=ai` and no claim of
   independent adjudication. `scripts.record_alert_ai_review` validates before
   replacing a draft; it does not generate labels or certify blinding.
6. Validate a draft:

```bash
python -m segmenter.alert_annotation_pilot check-review --inputs pilot/failure_alert_eval_blind_v1 --review <review-json>
```

Locked prefixes are refused by the API. Do not open a later prefix and then
claim an independent earlier judgment. UNREVIEWED is not CONTINUE. A first WARN
at a sampled checkpoint is not an exact onset; leave `earliest_identifiable_step`
null pending separate dense-prefix adjudication. Do not invent intervention
deadlines. Complete benign-range review and independent reference adjudication
are still needed before alert efficacy claims. Alarm evaluation labels remain
separate from memory-structurer SFT targets.
