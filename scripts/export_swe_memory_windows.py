"""Export prefix-causal memory-update windows for structurer annotation."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_verification_replay import clip_step, render, tokens


def windows(root, split, tokenizer, step_limit=8, token_limit=1000):
    for item in read_rows(root / "selection.jsonl"):
        if item["split"] != split:
            continue
        folder = root / split / item["id"]
        path = folder / "steps.jsonl"
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["step_hash"]:
            raise ValueError(f"Trace changed: {item['id']}")
        task = json.loads((folder / "task.json").read_text(encoding="utf-8"))["instruction"]
        steps = read_rows(path)
        records, previous = [], 0
        for step in steps:
            text = clip_step(tokenizer, render(step, True), token_limit)
            entry = dict(step_id=step["step_id"], text=text)
            proposed = "\n".join(row["text"] for row in [*records, entry])
            if records and (len(records) == step_limit or len(tokens(tokenizer, proposed)) > token_limit):
                cutoff = records[-1]["step_id"]
                yield dict(id=f"{item['id']}:{cutoff}", task=task, previous_cutoff=previous, window_steps=records)
                records, previous = [], cutoff
            records.append(entry)
        if records:
            yield dict(id=f"{item['id']}:{records[-1]['step_id']}", task=task,
                       previous_cutoff=previous, window_steps=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("pilot", "train", "development"), required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(windows(args.root, args.split, Tokenizer.from_file(str(args.tokenizer))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, rows)
    print(f"{len(rows)} memory-update windows")


if __name__ == "__main__":
    main()
