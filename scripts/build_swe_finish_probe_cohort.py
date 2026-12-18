"""Freeze candidate finish prefixes from SWE train/dev without reading outcomes."""
import argparse
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_verification_annotation import CHECK


def select(root, limit):
    for split in ("development", "train"):
        for row in read_rows(root / "selection.jsonl"):
            if row["split"] != split:
                continue
            packet = root / split / row["id"]
            steps = read_rows(packet / "steps.jsonl")
            if steps[-1]["record_kind"] != "terminal_control":
                continue
            candidates = [step["step_id"] for step in steps[:-1]
                          if step["tool"] == "execute_bash" and step.get("observation")
                          and CHECK.match((step.get("arguments") or {}).get("command", "").strip())]
            if not candidates:
                continue
            yield dict(case=row["id"], packet=packet.as_posix(), finish=steps[-1]["step_id"],
                       check_candidates=candidates, split=split, review_status="pending")
            limit -= 1
            if limit == 0:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    if args.limit < 1 or args.out.exists():
        parser.error("Use a positive limit and a new manifest path")
    rows = list(select(args.root, args.limit))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, rows)
    print(f"{len(rows)} candidate tasks with a real finish")


if __name__ == "__main__":
    main()
