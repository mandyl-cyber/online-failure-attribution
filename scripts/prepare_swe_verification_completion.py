"""Compare an explicit completion check on paired terminal and pre-terminal prefixes."""
import argparse
import json
from pathlib import Path

from scripts.build_swe_verification_blind import OUT, read_rows, write_rows

ARM = "memory_completion_check"


def prepare(requests):
    flat = {row["id"]: row for row in requests if row["arm"] == "memory_flat"}
    selected = []
    for row in flat.values():
        if row["terminal"]:
            case, step = row["id"].split(":")
            previous = flat[f"{case}:{int(step) - 1}"]
            if previous["terminal"]:
                raise ValueError(f"Expected an open-run control before {row['id']}")
            selected.extend(dict(item, arm=ARM, completion_check=True) for item in (previous, row))
    return selected


def summarize(requests, baseline, predictions):
    expected = {row["id"]: row for row in requests}
    old = {row["id"]: row for row in baseline
           if row["arm"] == "memory_flat" and row["status"] == "ok"}
    new = {}
    for row in predictions:
        key = row["id"]
        if row["arm"] != ARM or key not in expected:
            raise ValueError(f"Unexpected completion-check receipt: {key}")
        if row["status"] == "ok":
            if key in new:
                raise ValueError(f"Duplicate valid completion-check receipt: {key}")
            new[key] = row
    scoring = OUT / "scoring_only"
    gaps = {f"{row['case_id']}:{row['first_alert_interval'][0]}"
            for row in read_rows(scoring / "reference_events.jsonl")
            if row["type"] == "completion_verification_gap"}
    negatives = {row["id"]: row["decision"] for row in read_rows(
        scoring / "reference_negative_prefixes.jsonl")}
    comparisons = []
    for key, request in expected.items():
        reference = "completion_gap" if key in gaps else negatives.get(key)
        record = dict(id=key, terminal=request["terminal"], reference=reference)
        for name, predictions_by_id in (("baseline", old), ("completion_check", new)):
            candidate = predictions_by_id.get(key, {})
            record[name] = {field: candidate.get(field) for field in
                            ("decision", "observed_type", "evidence_steps", "evidence_status")}
        comparisons.append(record)
    return dict(expected=len(expected), valid_baseline=len(expected.keys() & old.keys()),
                valid_completion_check=len(new), comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    summary = commands.add_parser("summarize")
    for command in (prep, summary):
        command.add_argument("--requests", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    summary.add_argument("--baseline", type=Path, required=True)
    summary.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    requests = read_rows(args.requests)
    if args.command == "prepare":
        selected = prepare(requests)
        write_rows(args.out, selected)
        print(dict(requests=len(selected), terminal=sum(row["terminal"] for row in selected)))
    else:
        result = summarize(requests, read_rows(args.baseline), read_rows(args.predictions))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
