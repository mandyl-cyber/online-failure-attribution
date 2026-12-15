"""Render the same causal memory updates as flat and grouped verifier history."""
import argparse
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import OUT, read_rows, write_rows
from scripts.prepare_swe_verification_replay import clip_step, render, tokens


PILOT = Path("pilot/swe_verification_memory_v2")
HISTORY_BUDGET = 1200
CURRENT_BUDGET = 640


def fact_line(fact):
    update = f" Updates record [{fact['supersedes_step']}]." if "supersedes_step" in fact else ""
    return (f"[{fact['step']}] {fact['unit']} | {fact['kind']} | {fact['text']} "
            f"Source steps: {fact['evidence_steps']}.{update}")


def render_pair(facts):
    groups = defaultdict(list)
    for fact in reversed(facts):
        groups[fact["unit"]].append(fact_line(fact))
    return {
        "memory_flat": "\n".join(fact_line(fact) for fact in facts),
        "memory_grouped": "\n\n".join(
            f"## {unit}\n" + "\n".join(lines) for unit, lines in groups.items()),
    }


def pack_pair(tokenizer, available):
    selected = []
    for fact in reversed(available):
        candidate = [fact, *selected]
        if any(len(tokens(tokenizer, memory)) > HISTORY_BUDGET
               for memory in render_pair(candidate).values()):
            break
        selected = candidate
    return selected, render_pair(selected)


def load_updates(traces):
    indexed = {}
    for row in read_rows(PILOT / "memory_updates.jsonl"):
        case, step = row["case_id"], row["step"]
        trace = traces[case]
        key = (case, step)
        if key in indexed or not 1 <= step <= len(trace["steps"]):
            raise ValueError(f"Duplicate or unknown update: {key}")
        if not row["evidence_steps"] or any(not 1 <= item <= step for item in row["evidence_steps"]):
            raise ValueError(f"Non-causal evidence: {key}")
        prior = row.get("supersedes_step")
        if prior is not None and (prior >= step or indexed[case, prior]["unit"] != row["unit"]):
            raise ValueError(f"Invalid update parent: {key}")
        indexed[key] = row
    return indexed


def build(tokenizer):
    traces = {row["id"]: row for row in read_rows(OUT / "source_only/traces.jsonl")}
    updates = load_updates(traces)
    requests = []
    for case, trace in traces.items():
        task = trace["task"] + "\nAcceptance criterion: " + trace["acceptance"]["condition"]
        memory = []
        for step in trace["steps"]:
            cutoff = step["step_id"]
            selected, histories = pack_pair(tokenizer, memory)
            current = clip_step(tokenizer, render(step, False), CURRENT_BUDGET)
            visible = sorted({cutoff, *(ref for fact in selected for ref in fact["evidence_steps"])})
            for arm, history in histories.items():
                requests.append(dict(id=f"{case}:{cutoff}", arm=arm, task=task, current=current,
                                     terminal=step["record_kind"] == "terminal_control",
                                     history=history, history_tokens=len(tokens(tokenizer, history)),
                                     memory_steps=[fact["step"] for fact in selected],
                                     visible_step_ids=visible, require_event_type=True))
            if (case, cutoff) in updates:
                memory.append(updates[case, cutoff])
    return requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    requests = build(Tokenizer.from_file(str(args.tokenizer)))
    write_rows(args.out, requests)
    print({"requests": len(requests), "history_budget": HISTORY_BUDGET,
           "current_budget": CURRENT_BUDGET, "model_calls": 0})


if __name__ == "__main__":
    main()
