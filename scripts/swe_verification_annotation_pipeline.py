"""Export blind review packets, build replay arms, and score prefix decisions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_completion_independent import automated_record
from scripts.prepare_swe_verification_replay import clip_step, history_for, render, tokens

ARMS = ("recent_raw", "automatic_evidence", "reviewed_evidence")
STATES = {"VERIFIED", "FAILED", "RECHECK_REQUIRED", "UNRESOLVED"}
DECISIONS = ("PASS", "TOLERATE", "ALERT", "UNJUDGEABLE")


def packets(root, split, prefix_index=None):
    tasks = {row["id"]: row for row in read_rows(root / "selection.jsonl") if row["split"] == split}
    prefix_rows = [row for row in read_rows(prefix_index or (root / "prefix_index.jsonl")) if row["split"] == split]
    traces = {}
    for point in prefix_rows:
        cid, cutoff = point["task"], point["cutoff"]
        if point["id"] != f"{cid}:{cutoff}":
            raise ValueError(f"Invalid prefix ID: {point}")
        if cid not in traces:
            folder = root / split / cid
            filename = folder / "steps.jsonl"
            if hashlib.sha256(filename.read_bytes()).hexdigest() != tasks[cid]["step_hash"]:
                raise ValueError(f"Trace changed for {cid}")
            task = json.loads((folder / "task.json").read_text(encoding="utf-8"))["instruction"]
            traces[cid] = (task, read_rows(filename))
        task, steps = traces[cid]
        prefix = steps[:cutoff]
        if [step["step_id"] for step in prefix] != list(range(1, cutoff + 1)):
            raise ValueError(f"Unexpected step IDs in {point['id']}")
        yield dict(id=point["id"], task=task, steps=prefix)


def validate(packets_by_id, labels, status):
    by_id = {}
    for row in labels:
        key = row["id"]
        if key in by_id or key not in packets_by_id:
            raise ValueError(f"Unexpected annotation ID {key}")
        if row["review_status"] not in status:
            raise ValueError(f"Annotation status is not eligible for {key}")
        if row["verification_state"] not in STATES or row["decision"] not in DECISIONS:
            raise ValueError(f"Invalid state or decision for {key}")
        refs = row["evidence_steps"]
        visible = {step["step_id"] for step in packets_by_id[key]["steps"]}
        if not isinstance(refs, list) or not refs or any(type(ref) is not int or ref not in visible for ref in refs):
            raise ValueError(f"No valid source citation for {key}")
        for field in ("check_step", "last_relevant_change_step"):
            mark = row[field]
            if mark is not None and (type(mark) is not int or mark not in refs):
                raise ValueError(f"Uncited {field} for {key}")
        for field, choices in {
            "check_scope": {"required", "prerequisite", "partial", "unknown"},
            "observed_result": {"pass", "fail", "blocked", "unknown"},
            "applicability": {"current", "stale", "unknown"},
        }.items():
            if row[field] not in choices:
                raise ValueError(f"Invalid {field} for {key}")
        for field in ("requirement", "observation", "mechanism"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"Missing {field} for {key}")
        by_id[key] = row
    if by_id.keys() != packets_by_id.keys():
        raise ValueError("Annotations do not cover the requested split")
    return by_id


def requests(tokenizer, packet_rows, labels):
    for key, packet in packet_rows.items():
        yield from prefix_requests(tokenizer, key, packet, (labels[key],))


def prefix_requests(tokenizer, key, packet, published):
    *history, current_step = packet["steps"]
    terminal = current_step["record_kind"] == "terminal_control"
    current = clip_step(tokenizer, render(current_step, False), 640)
    rendered = [render(step, False) for step in history]
    common = dict(id=key, task=packet["task"], current=current, terminal=terminal,
                  prefix_verification_review=True, allow_unjudgeable=True)
    yield dict(common, arm=ARMS[0], history=history_for(tokenizer, rendered, 1000))
    recent = history_for(tokenizer, rendered, 700)
    steps, observation = automated_record(packet["steps"])
    auto = f"Source steps: {steps}\nObservation: {observation}"
    reviewed = [f"Published at step {fact['id'].rsplit(':', 1)[1]}."
                f" Required behavior: {fact['requirement']}."
                f" Source steps: {fact['evidence_steps']}. Observation: {fact['observation']}"
                for fact in published]
    for arm, value in zip(ARMS[1:], ([auto], reviewed)):
        evidence = history_for(tokenizer, value, 285)
        if not evidence and value:
            raise ValueError(f"Could not fit verification memory: {key}/{arm}")
        if len(tokens(tokenizer, recent + "\n" + evidence)) > 1000:
            raise ValueError(f"History budget overflow: {key}/{arm}")
        refs = [int(step) for line in re.findall(r"Source steps: \[([\d, ]*)\]", evidence)
                for step in line.split(",") if step.strip()]
        yield dict(common, arm=arm, history=recent, completion_coverage=evidence, visible_step_ids=refs)


def score_predictions(predictions, labels):
    valid = {}
    for row in predictions:
        key = row["id"], row["arm"]
        if key[0] not in labels or key[1] not in ARMS:
            raise ValueError(f"Unexpected prediction {key}")
        if row["status"] == "ok":
            if key in valid:
                raise ValueError(f"Duplicate valid prediction {key}")
            valid[key] = row
    result = {}
    for arm in ARMS:
        pairs = [(label, valid.get((key, arm))) for key, label in labels.items()]
        counts = Counter((label["decision"], (pred or {}).get("decision", "MISSING_OR_INVALID"))
                         for label, pred in pairs)
        result[arm] = {
            "valid": sum(pred is not None for _, pred in pairs),
            "exact": sum(n for (expected, observed), n in counts.items() if expected == observed),
            "confusion": [{"reference": expected, "prediction": observed, "count": n}
                          for (expected, observed), n in sorted(counts.items())],
            "cases": [{"reference": label, "prediction": pred} for label, pred in pairs],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "requests", "score"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path)
    source.add_argument("--packets", type=Path, help="Portable export of one review split")
    parser.add_argument("--index", type=Path, help="Custom prefix index for a separately reported supplement")
    parser.add_argument("--split", choices=("pilot", "train", "development", "locked_test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    rows = read_rows(args.packets) if args.packets else packets(args.root, args.split, args.index)
    data = {row["id"]: row for row in rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "export":
        write_rows(args.out, data.values())
        print(f"{len(data)} prefix-only review packets")
        return
    if not args.annotations:
        parser.error("--annotations is required")
    eligible = {"adjudicated", "ai_draft"} if args.split == "pilot" else {"adjudicated"}
    labels = validate(data, read_rows(args.annotations), eligible)
    if args.command == "requests":
        if not args.tokenizer:
            parser.error("--tokenizer is required")
        rows = list(requests(Tokenizer.from_file(str(args.tokenizer)), data, labels))
        write_rows(args.out, rows)
        print(f"{len(rows)} verifier requests")
    else:
        if not args.predictions:
            parser.error("--predictions is required")
        result = score_predictions(read_rows(args.predictions), labels)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print({arm: {key: row[key] for key in ("valid", "exact")} for arm, row in result.items()})


if __name__ == "__main__":
    main()
