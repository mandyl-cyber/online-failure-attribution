"""Score the nested-result replay without treating unresolved cases as negatives."""
import argparse
import json
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows

ARMS = ("outer_only", "nested_results")
REFERENCES = Path("pilot/swe_auto_coverage_transfer_v2/reference_endings.jsonl")


def score(references, predictions, arms=ARMS):
    expected = {(ref["id"], arm) for ref in references for arm in arms}
    valid = {}
    for row in predictions:
        key = row["id"], row["arm"]
        if key not in expected:
            raise ValueError(f"Unexpected prediction: {key}")
        if row["status"] == "ok":
            if key in valid:
                raise ValueError(f"Duplicate valid prediction: {key}")
            valid[key] = row

    return {
        arm: {
            "valid": sum((ref["id"], arm) in valid for ref in references),
            "required_alerts": sum(ref["decision"] == "ALERT" for ref in references),
            "required_alert_hits": sum(
                ref["decision"] == "ALERT" and valid.get((ref["id"], arm), {}).get("decision") == "ALERT"
                for ref in references
            ),
            "reference_decision_hits": {
                label: sum(ref["decision"] == label and
                           valid.get((ref["id"], arm), {}).get("decision") == label
                           for ref in references)
                for label in sorted({ref["decision"] for ref in references})
            },
            "cases": [
                {"reference": ref, "prediction": valid.get((ref["id"], arm))}
                for ref in references
            ],
        }
        for arm in arms
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=REFERENCES)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    args = parser.parse_args()
    report = score(read_rows(args.references), read_rows(args.predictions), args.arms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
