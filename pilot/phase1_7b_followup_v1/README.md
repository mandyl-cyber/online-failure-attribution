# Frozen 7B follow-up

48 reused development probes from eight long SWE trajectories. Five new memory
conditions yield 240 receipts and 166 unique prompts. Exactly identical prompts
reuse a single model response, including failures. No new annotations or training.

Run from the repository root:

```bash
bash remote_pilots/openhands_smoke/run_phase1_7b_followup.sh
```

Return `out/phase1_7b_followup_v1/`, including raw results, model identity,
preflight, engineering replay and report. Restart with the same command to resume.
Frozen inputs and code hashes are checked before inference. Do not regenerate
the pack remotely or mix a different model/checkpoint into this comparison.

The archived baseline and new outputs share a label-plus-source-ID criterion.
Original literal-quotation accuracy is reported separately. This is evidence
diagnosis with AI references, not human-validated online alarm accuracy.
