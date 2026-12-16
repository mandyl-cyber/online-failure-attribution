"""Score the independent completion replay by reference state and paired changes."""
import argparse
import json
from pathlib import Path
from statistics import median

from scripts.build_swe_verification_blind import read_rows
from scripts.prepare_swe_completion_independent import ARMS, PILOT
from scripts.score_swe_nested_result_replay import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    references = read_rows(PILOT / "scoring_only" / "references.jsonl")
    requests = {(row["id"], row["arm"]): row for row in read_rows(args.requests)}
    expected = {(ref["id"], arm) for ref in references for arm in ARMS}
    if requests.keys() != expected:
        raise ValueError("Requests do not cover the frozen reference cohort")
    predictions = read_rows(args.predictions)
    summary = score(references, predictions, ARMS)
    decisions = [{row["reference"]["id"]: (row["prediction"] or {}).get("decision")
                  for row in summary[arm]["cases"]} for arm in ARMS]
    for arm, arm_report in summary.items():
        cases = arm_report["cases"]
        arm_report["by_reference"] = {
            label: {
                "n": sum(row["reference"]["decision"] == label for row in cases),
                "missing_or_invalid": sum(row["reference"]["decision"] == label and not row["prediction"]
                                          for row in cases),
                **{decision: sum(row["reference"]["decision"] == label
                                 and (row["prediction"] or {}).get("decision") == decision
                                 for row in cases)
                   for decision in ("PASS", "ALERT", "UNJUDGEABLE", "TOLERATE")},
            }
            for label in ("PASS", "ALERT", "UNJUDGEABLE")
        }
        for row in cases:
            prediction = row["prediction"] or {}
            cited = set(prediction.get("evidence_steps") or [])
            row["reference_source_overlap"] = sorted(cited.intersection(row["reference"]["evidence_steps"]))
        latencies = [row["request_elapsed_ms"] for row in predictions
                     if row["arm"] == arm and "request_elapsed_ms" in row]
        arm_report["median_request_ms"] = median(latencies) if latencies else None
        arm_report["median_evidence_tokens"] = median(
            requests[ref["id"], arm]["evidence_tokens"] for ref in references)
    flips = []
    for ref in references:
        labels = [arm[ref["id"]] for arm in decisions]
        if len(set(labels)) > 1:
            flips.append(dict(id=ref["id"], reference=ref["decision"], decisions=dict(zip(ARMS, labels))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"arms": summary, "paired_flips": flips}, indent=2) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
