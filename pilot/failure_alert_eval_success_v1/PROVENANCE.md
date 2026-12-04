# Source and sampling provenance

Dataset: [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories).
Pinned revision: `68195a1450865274106246d0d0296a1d6807b88e`.
Additional shards: `train-00001-of-00012.parquet` through
`train-00003-of-00012.parquet`; total 282,526,265 bytes. Each file was verified
against its pinned size and SHA-256; see `admin/shard_manifest.json` and
`admin/source_snapshots.json`. Raw Parquet files are not redistributed in Git.

The exporter excludes existing local SWE task IDs, previously selected external
and supplementary task IDs, and the previously previewed task. It retains one
successful-terminal run per new task, requiring 80–400 complete observed pairs.
Three extra shards yielded 17 groups rather than the requested 24. This is
bounded outcome enrichment, not random deployment sampling or proof of safety.

`scripts/prepare_swe_success_enrichment.py` reuses the frozen external normalizer:
initial operating context and user task are retained; one fenced AI command is
paired with the following observed user text. Ambiguous command fences and wrong
role ordering are rejected. Unpaired terminal messages are tracked separately.
Thought outside the command fence and post-hoc evaluation/patch data are not
model inputs. All 17 exports were compared with their pinned original rows.

The committed manifest enables later reconstruction: copy it to
`out/nebius_success_enrichment_v1/shard_manifest.json` before running the exporter
with a fresh output directory. Full reconstruction also needs the original local
manifest and exclusion packs recorded in `protocol.json`. The source license is
CC BY 4.0 as stated in the dataset card; underlying repository and model terms
continue to apply. Keep original task/repository provenance when redistributing.
