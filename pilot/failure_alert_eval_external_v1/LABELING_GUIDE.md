# Long-source alert review

**Follow-up restriction:** original N numbering may reveal terminal outcome.
The command below is a historical interface example, not a blind evaluation
procedure. Use the [neutral-pool guide](../failure_alert_eval_blind_v1/LABELING_GUIDE.md)
for new independent reviews. N002's existing AI judgments are rubric examples only.

Use the same CONTINUE / WARN / UNDETERMINED definitions and review-receipt fields
as the [supplementary labeling guide](../failure_alert_eval_supplement_v1/LABELING_GUIDE.md).
Its 50–79-record population description applies only to that older pack. Here,
each trajectory has 83–390 **complete action-observation pairs**.

Open prefixes only through the API, for example:

```bash
python -m segmenter.alert_annotation_pilot packet --inputs pilot/failure_alert_eval_external_v1 --trace N002 --through 8 --out out/external_alert_review
```

The API refuses locked_test. Keep model-visible material free of admin outcomes,
post-hoc evaluation, future prefixes, and retrospective error labels. Do not open
complete source files and then claim independent prefix-only review.

All forms begin UNREVIEWED. That is neither CONTINUE nor an alert negative. Write
AI drafts to ai_reviews/, retain reviewer_type=ai, bind the actual prefix hash and
declared monotone exposures, and validate with check-review.

Time is indexed by completed observed pairs. The final unobserved agent message is
outside this timeline. It is not a fabricated empty observation and must not be
used to claim the monitor prevented an already executed action. Onset/deadline
uncertainty remains explicit; a sampled first WARN is not an exact first error.

Source extraction checks are complete; semantic alert reference annotation and
whole-run benign-range review are not. No Verifier evaluation should report
recall or false alarms from these blank templates.
