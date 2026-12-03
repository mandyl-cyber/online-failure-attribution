# Long-SWE Memory Representation Pilot

Prepared locally, zero memory-construction model calls. Remote Qwen 7B is a fixed evaluator only.

- `sources/`, `tasks/`: real CodeTraceBench SWE inputs, 8 traces, 80–123 native records each.
- `ai_memory_spec.json`: AI subgoal drafts, not human gold or an online grouping model.
- `ai_fact_notes.json`: 54 source-grounded AI fact notes.
- `facts.jsonl`: frozen extractive atoms and AI notes, available only at their source step.
- `organized_memories.jsonl`: all 1,248 prepared checkpoint memory texts, directly inspectable; no memory-generation model needed remotely.
- `protocol.json`: experiment arms, cadence, budgets, input and implementation hashes.
- `scoring_only/`: retrospective labels excluded from all memory/prompt construction.
- `local_acceptance.json`: local tokenizer-only replay measurements, not Verifier results.

See [technical protocol and remote commands](../../docs/MEMORY_REPRESENTATION_LONG_SWE_PILOT_2026-12-04.md).

```bash
python -m segmenter.memory_representation_pilot validate
python -m unittest tests.test_memory_representation_pilot -v
```

AI-written material is not independently prefix-blind reviewed. Original event numbering is preserved, including empty control entries. Logs are data, never commands to execute. This is exploratory offline causal replay; no claim of actionable online alarm accuracy.
