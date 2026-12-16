"""Build causal verifier checkpoints and score adjudicated alarm windows."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_verification_annotation import CHECK
from scripts.swe_verification_annotation_pipeline import ARMS, packets, prefix_requests, validate


def build(root, split, labels, tokenizer):
    sources = list(packets(root, split))
    by_id = validate({row["id"]: row for row in sources}, labels,
                     {"adjudicated", "ai_draft"} if split == "pilot" else {"adjudicated"})
    by_task = defaultdict(list)
    for row in sources:
        by_task[row["id"].rsplit(":", 1)[0]].append(row)
    for task, prefixes in by_task.items():
        ordered = sorted(prefixes, key=lambda row: row["steps"][-1]["step_id"])
        longest = ordered[-1]
        published = []
        for step in longest["steps"]:
            cutoff = step["step_id"]
            key = f"{task}:{cutoff}"
            if key in by_id:
                published.append(by_id[key])
            args = step["arguments"] or {}
            command = args.get("command", "")
            if (cutoff % 8 == 0 or step["record_kind"] == "terminal_control"
                    or (isinstance(command, str) and CHECK.match(command.strip()))):
                current = dict(task=longest["task"], steps=longest["steps"][:cutoff])
                yield from prefix_requests(tokenizer, key, current, published)


def score_windows(requests, predictions, events, negatives):
    planned = {(row["id"], row["arm"]) for row in requests}
    valid = {}
    for row in predictions:
        key = row["id"], row["arm"]
        if key not in planned:
            raise ValueError(f"Unexpected checkpoint: {key}")
        if row["status"] == "ok":
            if key in valid:
                raise ValueError(f"Duplicate valid checkpoint: {key}")
            valid[key] = row
    result = {}
    for arm in ARMS:
        windows = []
        for event in events:
            if event["review_status"] != "adjudicated":
                raise ValueError(f"Alarm window is not adjudicated: {event['id']}")
            start, deadline = event["first_alert_interval"]
            end = event["last_active_step"]
            if not (1 <= start <= deadline <= end):
                raise ValueError(f"Invalid alarm window: {event['id']}")
            expected = [(f"{event['task']}:{step}", arm) for step in range(start, end + 1)]
            scheduled = [(entry, index) for index, entry in enumerate(expected, start) if entry in planned]
            alerts = [index for entry, index in scheduled if valid.get(entry, {}).get("decision") == "ALERT"]
            unknown = any(entry not in valid for entry, _ in scheduled)
            if alerts:
                status = "timely" if alerts[0] <= deadline else "late"
            else:
                status = "incomplete" if unknown else "miss"
            windows.append(dict(id=event["id"], status=status, first_valid_alert=alerts[0] if alerts else None,
                                prior_checkpoint_missing=bool(alerts and any(
                                    step < alerts[0] and entry not in valid for entry, step in scheduled)),
                                scheduled=len(scheduled), duplicate_alerts=max(0, len(alerts) - 1)))
        negative_rows = []
        for ref in negatives:
            if ref["review_status"] != "adjudicated":
                raise ValueError(f"Negative checkpoint is not adjudicated: {ref['id']}")
            key = ref["id"], arm
            if key in planned:
                negative_rows.append(dict(id=ref["id"], decision=valid.get(key, {}).get("decision")))
        result[arm] = dict(windows=windows, negative_checkpoints=negative_rows,
                           planned=sum(name == arm for _, name in planned),
                           valid=sum(name == arm for _, name in valid),
                           scored_negatives=sum(row["decision"] is not None for row in negative_rows),
                           false_alarms=sum(row["decision"] == "ALERT" for row in negative_rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("build")
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--split", choices=("pilot", "development", "locked_test"), required=True)
    prepare.add_argument("--annotations", type=Path, required=True)
    prepare.add_argument("--tokenizer", type=Path, required=True)
    score = commands.add_parser("score")
    for option in ("requests", "predictions", "events", "negatives"):
        score.add_argument("--" + option, type=Path, required=True)
    for command in (prepare, score):
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "build":
        rows = list(build(args.root, args.split, read_rows(args.annotations),
                          Tokenizer.from_file(str(args.tokenizer))))
        write_rows(args.out, rows)
        print(f"{len(rows)} requests across {len(rows) // len(ARMS)} chronological checkpoints")
    else:
        report = score_windows(*(read_rows(getattr(args, name)) for name in (
            "requests", "predictions", "events", "negatives")))
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
