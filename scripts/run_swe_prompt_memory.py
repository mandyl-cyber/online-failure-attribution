"""Replay sealed windows through the prompt used by the future structurer SFT."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.compile_swe_verification_training import MEMORY_PROMPT, check_memory
from scripts.prepare_swe_verification_replay import tokens
from scripts.run_swe_alert_memory_7b import request_completion


def update(prior, output, previous, cutoff, tokenizer, budget):
    changes = json.loads(output)["entries"]
    if not isinstance(changes, list) or any(not isinstance(row, dict) for row in changes):
        raise ValueError("Expected a JSON entries array")
    prior_keys = {row["key"] for row in prior}
    for row in changes:
        # A key is bookkeeping. A new fact still has to provide all semantic fields
        # and pass the same source checks as a model-supplied key.
        if "key" not in row and row.get("operation", "append") == "append":
            identity = json.dumps([row["kind"], row["scope"], row["observation"]], ensure_ascii=False)
            row["key"] = "fact_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
            row["operation"] = "supersede" if row["key"] in prior_keys else "append"
    check_memory(prior, changes, previous, cutoff)
    by_key = {row["key"]: row for row in prior}
    for row in changes:
        by_key[row["key"]] = {key: row[key] for key in (
            "key", "kind", "scope", "observation", "source_steps")}
    ordered = sorted(by_key.values(), key=lambda row: (
        row["kind"] != "requirement", row["kind"] == "agent_claim", -max(row["source_steps"])))
    kept, evicted = [], []
    for row in ordered:
        if len(tokens(tokenizer, json.dumps([*kept, row], ensure_ascii=False))) <= budget:
            kept.append(row)
        else:
            evicted.append(row["key"])
    return changes, kept, evicted


def replay(windows, tokenizer, budget, complete):
    memories, cutoffs = {}, {}
    for window in windows:
        key = window["id"]
        task, number = key.rsplit(":", 1)
        cutoff, previous = int(number), window["previous_cutoff"]
        steps = window["window_steps"]
        if (previous != cutoffs.get(task, 0)
                or [step["step_id"] for step in steps] != list(range(previous + 1, cutoff + 1))):
            raise ValueError(f"Noncontiguous window: {key}")
        prior = memories.get(task, [])
        messages = [dict(role="system", content=MEMORY_PROMPT),
                    dict(role="user", content=json.dumps(dict(
                        task=window["task"], previous_memory=prior, new_steps=steps), ensure_ascii=False))]
        output = complete(messages)
        try:
            changes, memory, evicted = update(prior, output, previous, cutoff, tokenizer, budget)
            receipt = dict(status="ok", updates=changes, memory=memory, evicted_keys=evicted)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            memory = prior
            receipt = dict(status="invalid", error=str(error), raw_response=output, memory=memory)
        memories[task], cutoffs[task] = memory, cutoff
        yield dict(id=key, sealed_at_step=cutoff, **receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--memory-budget", type=int, default=512)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.memory_budget < len(tokens(tokenizer, "[]")):
        parser.error("Memory budget must fit an empty record")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def complete(messages):
        return request_completion(f"http://127.0.0.1:{args.port}/v1", dict(
            model=args.model, messages=messages, temperature=0, max_tokens=640))
    with args.out.open("x", encoding="utf-8") as handle:
        for row in replay(read_rows(args.windows), tokenizer, args.memory_budget, complete):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(row["id"], row["status"], flush=True)


if __name__ == "__main__":
    main()
