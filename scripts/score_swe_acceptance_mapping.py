"""Compare a finish-gated mapping against frozen verifier receipts."""
import argparse
import json
from pathlib import Path

from scripts.run_swe_alert_memory_labels import COVERAGE_LABELS, LABELS, messages, prompt_fingerprint, read_rows
from scripts.swe_acceptance_reasoning_pilot import PILOT


def map_decision(coverage, terminal):
    """Request review at completion when the core check is unresolved."""
    if coverage not in COVERAGE_LABELS or type(terminal) is not bool:
        raise ValueError("Expected a validated coverage label and terminal flag")
    if coverage == "COVERED":
        return "PASS"
    return "ALERT" if terminal else "TOLERATE"


def receipts(path, inputs, staged):
    result = {}
    for row in read_rows(path):
        key = row["id"], row["arm"]
        if key in result or key not in inputs or row["decision"] not in LABELS:
            raise ValueError(f"Unexpected receipt: {path}/{key}")
        if row["prompt_sha256"] != prompt_fingerprint(messages(inputs[key], "completion_gate"), staged):
            raise ValueError(f"Prompt mismatch: {path}/{key}")
        result[key] = row
    if result.keys() != inputs.keys():
        raise ValueError(f"Incomplete receipts: {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("return_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    args = parser.parse_args()
    inputs = {(r["id"], r["arm"]): r for r in read_rows(args.pilot / "requests.jsonl")}
    direct = receipts(args.return_dir / "direct/predictions.jsonl", inputs, False)
    staged = receipts(args.return_dir / "two_step/predictions.jsonl", inputs, True)
    if len({r["model_path"] for r in (*direct.values(), *staged.values())}) != 1:
        raise ValueError("Mixed model paths")
    rows = [
        dict(id=key[0], terminal=request["terminal"], coverage=staged[key]["coverage"],
             direct=direct[key]["decision"], two_step=staged[key]["decision"],
             mapped=map_decision(staged[key]["coverage"], request["terminal"]))
        for key, request in inputs.items()
    ]
    refs = {r["id"]: r["decision"] for r in read_rows(args.pilot / "scoring_only/references.jsonl")}
    if set(refs) != {row["id"] for row in rows}:
        raise ValueError("Unexpected reference set")
    for row in rows:
        row["reference"] = refs[row["id"]]
    scores = {}
    for arm in ("direct", "two_step", "mapped"):
        scores[arm] = dict(
            agreement=sum(r[arm] == r["reference"] for r in rows), inputs=len(rows),
            alert_hits=sum(r[arm] == r["reference"] == "ALERT" for r in rows),
            alert_inputs=sum(r["reference"] == "ALERT" for r in rows),
            false_alerts=sum(r[arm] == "ALERT" != r["reference"] for r in rows),
            non_alert_inputs=sum(r["reference"] != "ALERT" for r in rows),
        )
    output = json.dumps(dict(scores=scores, details=rows), indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
