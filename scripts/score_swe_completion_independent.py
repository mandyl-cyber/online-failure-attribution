"""Score the independent completion replay by reference state and paired changes."""
import argparse
import json
from pathlib import Path
from statistics import median

from scripts.build_swe_verification_blind import read_rows
from scripts.prepare_swe_completion_independent import ARMS, PILOT
from scripts.score_swe_nested_result_replay import score
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    arms = args.arms
    references = read_rows(PILOT / "scoring_only" / "references.jsonl")
    requests = {(row["id"], row["arm"]): row for row in read_rows(args.requests)}
    expected = {(ref["id"], arm) for ref in references for arm in arms}
    if requests.keys() != expected:
        raise ValueError("Requests do not cover the frozen reference cohort")
    predictions = read_rows(args.predictions)
    summary = score(references, predictions, arms)
    tokenizer = Tokenizer.from_file(str(args.tokenizer)) if args.tokenizer else None
    if tokenizer is None and any("evidence_tokens" not in row for row in requests.values()):
        parser.error("--tokenizer is required for modified evidence whose token counts are not frozen")
    decisions = [{row["reference"]["id"]: (row["prediction"] or {}).get("decision")
                  for row in summary[arm]["cases"]} for arm in arms]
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
        arm_requests = [requests[ref["id"], arm] for ref in references]
        arm_report["median_evidence_tokens"] = median(
            len(tokenizer.encode(row["completion_coverage"], add_special_tokens=False).ids)
            if tokenizer and row.get("completion_coverage") else row["evidence_tokens"]
            for row in arm_requests)
    flips = []
    for ref in references:
        labels = [arm[ref["id"]] for arm in decisions]
        if len(set(labels)) > 1:
            flips.append(dict(id=ref["id"], reference=ref["decision"], decisions=dict(zip(arms, labels))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"arms": summary, "paired_flips": flips}, indent=2) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
