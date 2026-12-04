# Source and normalization

- Source: [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories).
- Revision: `68195a1450865274106246d0d0296a1d6807b88e`.
- Shard: `data/train-00000-of-00012.parquet`, 89,182,938 bytes.
- SHA-256: `5a395e8c7bb8ddc4b8f4d268506b3a0e2cf9b5ec3922600117322fe788067a13`.
- The dataset card declares CC BY 4.0 and asks users to respect underlying
  repository licenses and applicable generation-model terms; see its original
  [license notice](https://huggingface.co/datasets/nebius/SWE-agent-trajectories/blob/main/README.md#license).

A normalized step is exactly one unambiguous fenced action in an `ai` message
plus the following `user` observation. Reasoning outside the code fence is not
given to the monitor. The original system operating context and initial user
instruction are preserved as initially visible context. Post-hoc generated patches
and evaluation logs are not exported as model inputs.

Ambiguous code blocks, missing observations inside a run, or unexpected role
sequences reject the candidate. Observed empty strings remain empty. A final agent
message without an observation is recorded administratively and never padded into
a completed pair. Among the selected runs, 59 tails are unobserved actions and one
is exact `submit` control; the paired timeline does not claim a final observation
or prove intervention before that unobserved action.

Only the first shard was scanned: 6,670 runs, 261 eligible runs from 144 task IDs
after exclusions and strict parsing. Known local SWE task IDs and the API-previewed
issue were excluded. Successful-long groups were enriched where available; only
seven such groups existed in this shard. Hash-ordered task selection and one run
per task produced 60 candidates. This is not random deployment sampling.

Task-ID/content separation is checked. Semantic near-duplicate issue descriptions
across differently named tasks have not yet been exhaustively audited. Source
models/harness differ from the earlier CodeTraceBench pilot; report sources
separately rather than mixing scores or assuming a matched model population.

All exports were re-normalized from their pinned Parquet rows and matched exactly.
The raw 89 MB shard remains a local cache; it is not committed to GitHub.
