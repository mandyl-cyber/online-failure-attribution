"""Build observed verification records and run a deterministic completion check."""
import argparse
import json
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_verification_completion import summarize

FACTS = Path("pilot/swe_verification_memory_v2/completion_coverage_facts.jsonl")


def build(requests):
    cases = {row["case_id"]: row for row in read_rows(FACTS)}
    prompts, receipts = [], []
    for request in requests:
        case, step = request["id"].split(":")
        cutoff = int(step)
        fact = cases[case]
        checks = [check for check in fact["checks"] if check["step"] <= cutoff]
        visible = sorted(set(request["visible_step_ids"]) | {check["step"] for check in checks})
        coverage = "\n".join([
            f"Required check: {fact['required_check']}",
            *(f"[{check['step']}] {check['target']} | {check['outcome']} | {check['observation']}"
              for check in checks),
        ])
        prompts.append(dict(request, completion_coverage=coverage, visible_step_ids=visible))
        matching = [check for check in checks if check["target"] == fact["required_check"]]
        supported = bool(matching) and matching[-1]["outcome"] == "pass"
        decision = ("PASS" if supported else "ALERT") if request["terminal"] else "TOLERATE"
        cited = matching[-1:] if supported else checks[-2:]
        receipts.append(dict(id=request["id"], arm=request["arm"], status="ok", decision=decision,
                             observed_type="completion_verification_gap" if decision == "ALERT" else None,
                             evidence_steps=[check["step"] for check in cited],
                             evidence_status="valid" if cited else "empty"))
    return prompts, receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True,
                        help="Requests from prepare_swe_verification_completion.")
    parser.add_argument("--baseline", type=Path, required=True, help="Original flat-model receipts.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    requests, decisions = build(read_rows(args.requests))
    write_rows(args.out / "requests.jsonl", requests)
    write_rows(args.out / "rule_predictions.jsonl", decisions)
    report = summarize(requests, read_rows(args.baseline), decisions)
    (args.out / "rule_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
