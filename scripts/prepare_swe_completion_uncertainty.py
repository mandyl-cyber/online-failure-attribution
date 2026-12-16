"""Freeze a 2x2 completion replay from the returned automatic-evidence requests."""
import argparse
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_completion_independent import PILOT

ARMS = ("automatic_control", "recognition_unknown", "evidence_first", "both")
ORIGINAL = "Source steps: []\nObservation: No verification invocation recognized."
REVISED = ("Source steps: []\nObservation: The extractor has no recognized verification record "
           "in its supported command formats. Verification status is unknown from this record.")


def build(inputs):
    ids = {f"{row['id']}:{row['cutoff']}" for row in read_rows(PILOT / "inventory.jsonl")}
    automatic = [row for row in read_rows(inputs) if row["arm"] == "automatic_evidence"]
    if len(automatic) != len(ids) or {row["id"] for row in automatic} != ids:
        raise ValueError("Expected the automatic evidence requests for the frozen cohort")
    for row in automatic:
        if not row["terminal"] or not row["allow_unjudgeable"]:
            raise ValueError(f"Unexpected request protocol for {row['id']}")
        evidence = row["completion_coverage"]
        revised = REVISED if evidence == ORIGINAL else evidence
        updated = dict(row, completion_coverage=revised)
        if revised != evidence:
            updated.pop("evidence_tokens")
        yield dict(row, arm=ARMS[0])
        yield dict(updated, arm=ARMS[1])
        yield dict(row, arm=ARMS[2], completion_evidence_first=True)
        yield dict(updated, arm=ARMS[3], completion_evidence_first=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(build(args.inputs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, rows)
    changed = sum(rows[i]["completion_coverage"] != rows[i + 1]["completion_coverage"]
                  for i in range(0, len(rows), len(ARMS)))
    print(f"{len(rows)} requests, {changed} prefixes affected by evidence wording")


if __name__ == "__main__":
    main()
