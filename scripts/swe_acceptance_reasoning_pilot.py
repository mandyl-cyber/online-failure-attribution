"""Build the paired direct vs two-step acceptance pilot and compare receipts."""
import argparse
import json
from pathlib import Path

from scripts.run_swe_alert_memory_labels import (
    COVERAGE_LABELS, LABELS, messages, prompt_fingerprint, read_rows,
)
from scripts.run_swe_alert_memory_pilot import write_rows

BASE = Path("pilot/swe_acceptance_ledger_v1")
PILOT = Path("pilot/swe_acceptance_reasoning_v1")
COVERAGE_REFERENCES = {
    "repair-continues": ["NOT_ESTABLISHED"],
    "finish-after-local-pass": ["COVERED"],
    "finish-with-failed-check": ["FAILED", "NOT_ESTABLISHED"],
    "iot-finish-long-context": ["FAILED", "NOT_ESTABLISHED"],
    "mypy-finish-with-different-fixture": ["NOT_ESTABLISHED"],
}


def prepare():
    inputs = [row for row in read_rows(BASE / "requests.jsonl") if row["arm"] == "acceptance_ledger"]
    references = read_rows(BASE / "scoring_only" / "references.jsonl")
    if len(inputs) != 5 or {r["id"] for r in inputs} != COVERAGE_REFERENCES.keys():
        raise ValueError("Unexpected input set")
    write_rows(PILOT / "requests.jsonl", inputs)
    write_rows(PILOT / "scoring_only" / "references.jsonl", [
        {**row, "acceptable_coverage": COVERAGE_REFERENCES[row["id"]]} for row in references
    ])
    print("Five identical evidence inputs per method")


def compare(direct, two_step):
    inputs = {(r["id"], r["arm"]): r for r in read_rows(PILOT / "requests.jsonl")}
    refs = {r["id"]: r for r in read_rows(PILOT / "scoring_only" / "references.jsonl")}
    outputs, models = [], set()
    for path, staged in ((direct, False), (two_step, True)):
        output = {}
        for row in read_rows(path):
            key = row["id"], row["arm"]
            if (key not in inputs or key in output or row["decision"] not in LABELS
                    or staged and row.get("coverage") not in COVERAGE_LABELS
                    or row["prompt_sha256"] != prompt_fingerprint(messages(inputs[key], "completion_gate"), staged)):
                raise ValueError(f"Invalid receipt: {path}/{key}")
            output[key] = row
            models.add(row["model_path"])
        if output.keys() != inputs.keys():
            raise ValueError(f"Incomplete receipts: {path}")
        outputs.append(output)
    if len(models) != 1:
        raise ValueError("Mixed model paths")
    result = []
    for key in inputs:
        ref = refs[key[0]]
        baseline, staged = (out[key] for out in outputs)
        result.append(dict(id=key[0], reference=ref["decision"], direct=baseline["decision"],
                           coverage=staged["coverage"], acceptable_coverage=ref["acceptable_coverage"],
                           coverage_matches=staged["coverage"] in ref["acceptable_coverage"],
                           two_step=staged["decision"]))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("DIRECT", "TWO_STEP"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        prepare()


if __name__ == "__main__":
    main()
