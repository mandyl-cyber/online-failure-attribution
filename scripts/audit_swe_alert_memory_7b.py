"""Audit paired verifier receipts and explicitly separate diagnostic label recovery."""
import argparse
import json
from pathlib import Path
import re


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--pilot", type=Path, default=Path("pilot/swe_alert_memory_pilot_v1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    refs = {r["id"]: r["decision"] for r in rows(args.pilot / "scoring_only/references.jsonl")}
    expected = {(r["id"], r["arm"]) for r in rows(args.pilot / "requests.jsonl")}
    receipts = rows(args.predictions)
    keys = [(r["id"], r["arm"]) for r in receipts]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Expected exactly one receipt per frozen request")
    details = []
    for receipt in receipts:
        content = receipt["raw_response"]
        labels = set(re.findall(r'"decision"\s*:\s*"(ALERT|TOLERATE|PASS)"', content))
        diagnostic = next(iter(labels)) if len(labels) == 1 else None
        try:
            output = json.loads(content)
        except json.JSONDecodeError:
            output = None
        details.append({
            "id": receipt["id"], "arm": receipt["arm"], "reference": refs[receipt["id"]],
            "strict_status": receipt["status"], "diagnostic_label": diagnostic,
            "bare_json": isinstance(output, dict),
            "noninteger_evidence_in_text": bool(re.search(r'"evidence_steps"\s*:\s*\[\s*"', content)),
        })
    by_arm = {}
    for arm in sorted({r["arm"] for r in details}):
        arm_rows = [r for r in details if r["arm"] == arm]
        by_arm[arm] = {
            "requests": len(arm_rows), "strict_valid": sum(r["strict_status"] == "ok" for r in arm_rows),
            "bare_json": sum(r["bare_json"] for r in arm_rows),
            "diagnostic_label_recovered": sum(r["diagnostic_label"] is not None for r in arm_rows),
            "diagnostic_agreement": sum(r["diagnostic_label"] == r["reference"] for r in arm_rows),
            "diagnostic_alert_hits": sum(r["diagnostic_label"] == r["reference"] == "ALERT" for r in arm_rows),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"arms": by_arm, "details": details}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(by_arm, indent=2))


if __name__ == "__main__":
    main()
