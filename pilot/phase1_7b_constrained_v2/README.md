# Frozen constrained-readout follow-up

This protocol references the unchanged `pilot/phase1_7b_followup_v1` pack by hash.
The five memory conditions, prompts, reference answers and base model are unchanged.
Only generation is constrained to complete JSON containing a label and visible IDs.

```bash
bash remote_pilots/openhands_smoke/run_phase1_7b_constrained.sh
```

Eight frozen unique smoke prompts must pass format/completion checks before full
inference. No semantic accuracy gate, hidden retries, or answer repair. Smoke
receipts are reused: 166 total unique calls for 240 condition receipts.

Return `out/phase1_7b_constrained_v2/`. Keep V1 outputs intact. Runtime failures stop
the batch; inspect them before choosing an explicitly new output directory.

Valid JSON is not necessarily a correct prediction. This remains a development
study using AI references, not human-validated failure alerting.
