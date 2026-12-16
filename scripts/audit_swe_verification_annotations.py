"""Validate independent annotation sheets and export a blinded adjudication queue."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.swe_verification_annotation_pipeline import validate


def audit(packets_by_id, primary, secondary):
    eligible = {"ai_draft", "independent_review", "adjudicated"}
    left = validate(packets_by_id, primary, eligible)
    right = validate(packets_by_id, secondary, eligible)
    counts = Counter()
    queue = []
    for key, first in left.items():
        second = right[key]
        mismatches = [name for name in ("verification_state", "decision", "mechanism", "check_scope",
                                        "observed_result", "applicability")
                      if first[name] != second[name]]
        counts["different_source_set"] += set(first["evidence_steps"]) != set(second["evidence_steps"])
        counts.update(mismatches)
        if mismatches:
            # Reviewer identities and previous model answers are absent from adjudication.
            candidates = [{field: item[field] for field in (
                "requirement", "observation", "verification_state", "decision", "mechanism",
                "evidence_steps", "check_scope", "observed_result", "applicability",
                "check_step", "last_relevant_change_step"
            )} for item in (first, second)]
            if sum(key.encode("utf-8")) % 2:
                candidates.reverse()
            queue.append(dict(id=key, differences=mismatches, candidates=candidates))
    return dict(n=len(left), differences=dict(counts), disagreements=len(queue)), queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--secondary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {row["id"]: row for row in read_rows(args.packets)}
    result, queue = audit(data, read_rows(args.primary), read_rows(args.secondary))
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "disagreements.jsonl", queue)
    (args.out / "agreement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
