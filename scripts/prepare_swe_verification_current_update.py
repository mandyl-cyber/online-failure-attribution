"""Test applying current-step memory updates before verifier decisions."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import OUT, read_rows, write_rows
from scripts.prepare_swe_verification_memory_v2 import build, load_updates, pack_pair, tokens

ARM = "memory_current_update"


def prepare(tokenizer):
    traces = {row["id"]: row for row in read_rows(OUT / "source_only/traces.jsonl")}
    updates = load_updates(traces)
    requests = []
    for baseline in build(tokenizer):
        if baseline["arm"] != "memory_flat":
            continue
        case, cutoff = baseline["id"].split(":")
        cutoff = int(cutoff)
        if (case, cutoff) not in updates:
            continue
        facts = [updates[case, step] for step in baseline["memory_steps"]]
        selected, histories = pack_pair(tokenizer, [*facts, updates[case, cutoff]])
        history = histories["memory_flat"]
        visible = sorted({cutoff, *(step for fact in selected for step in fact["evidence_steps"])})
        requests.append(dict(baseline, arm=ARM, history=history,
                             history_tokens=len(tokens(tokenizer, history)),
                             memory_steps=[fact["step"] for fact in selected],
                             visible_step_ids=visible))
    return requests


def overlay(baseline, attempted, requests):
    """Reuse original decisions only at prefixes with no current update."""
    ids = {row["id"] for row in requests}
    receipts = [dict(row, arm=ARM) for row in baseline
                if row["arm"] == "memory_flat" and row["id"] not in ids]
    for row in attempted:
        if row["arm"] != ARM or row["id"] not in ids:
            raise ValueError(f"Unexpected current-update receipt: {row['id']}")
        receipts.append(row)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("prepare")
    build_parser.add_argument("--tokenizer", type=Path, required=True)
    score_parser = commands.add_parser("overlay")
    score_parser.add_argument("--baseline", type=Path, required=True)
    score_parser.add_argument("--predictions", type=Path, required=True)
    score_parser.add_argument("--requests", type=Path, required=True)
    for command in (build_parser, score_parser):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        requests = prepare(Tokenizer.from_file(str(args.tokenizer)))
        write_rows(args.out, requests)
        print(json.dumps(dict(requests=len(requests), model_calls=0)))
    else:
        receipts = overlay(read_rows(args.baseline), read_rows(args.predictions),
                           read_rows(args.requests))
        write_rows(args.out, receipts)


if __name__ == "__main__":
    main()
