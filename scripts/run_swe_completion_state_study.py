"""Prepare state-only replay requests or score states and their mapped decisions."""
import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_completion_independent import ARMS, PILOT
from scripts.score_swe_nested_result_replay import score
from scripts.swe_completion_evidence_state import DECISIONS

REVIEW_STATES = {
    "verified": "VERIFIED",
    "failed": "FAILED",
    "stale": "RECHECK_REQUIRED",
    "missing": "RECHECK_REQUIRED",
    "scope_unclear": "UNRESOLVED",
}
ORACLE = "reviewed_state_control"


def prepare(requests, references):
    expected = {(row["id"], arm) for row in references for arm in ARMS}
    if len(requests) != len(expected) or {(row["id"], row["arm"]) for row in requests} != expected:
        raise ValueError("Expected one request per frozen case and evidence arm")
    for source in requests:
        if not source["terminal"]:
            raise ValueError(f"Nonterminal request: {source['id']}")
        request = dict(source, verification_state_only=True, require_event_type=False)
        yield request


def evaluate(references, predictions, arms=ARMS):
    references = [dict(row, verification_state=REVIEW_STATES[row["kind"]]) for row in references]
    oracle = [dict(id=row["id"], arm=ORACLE, status="ok", verification_state=row["verification_state"],
                   decision=DECISIONS[row["verification_state"]], evidence_steps=row["evidence_steps"])
              for row in references]
    for row in predictions:
        if row["status"] == "ok" and DECISIONS[row["verification_state"]] != row["decision"]:
            raise ValueError(f"Decision does not follow policy: {row['id']}/{row['arm']}")
    report = score(references, predictions + oracle, (*arms, ORACLE))
    for result in report.values():
        states = Counter()
        decisions = Counter()
        for case in result["cases"]:
            ref, pred = case["reference"], case["prediction"] or {}
            states[ref["verification_state"], pred.get("verification_state", "MISSING_OR_INVALID")] += 1
            decisions[ref["decision"], pred.get("decision", "MISSING_OR_INVALID")] += 1
            case["reference_source_overlap"] = sorted(
                set(ref["evidence_steps"]).intersection(pred.get("evidence_steps", [])))
        result["verification_state_hits"] = sum(count for (expected, observed), count in states.items()
                                                if expected == observed)
        result["state_confusion"] = [
            dict(reference=expected, prediction=observed, count=count)
            for (expected, observed), count in sorted(states.items())
        ]
        result["decision_confusion"] = [
            dict(reference=expected, prediction=observed, count=count)
            for (expected, observed), count in sorted(decisions.items())
        ]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "score"):
        command = subcommands.add_parser(name)
        command.add_argument("--inputs", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "score":
            command.add_argument("--references", type=Path,
                                 default=PILOT / "scoring_only" / "references.jsonl")
            command.add_argument("--arms", nargs="+", default=ARMS)
    args = parser.parse_args()
    inputs = read_rows(args.inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        requests = list(prepare(inputs, read_rows(PILOT / "scoring_only" / "references.jsonl")))
        write_rows(args.out, requests)
        print(f"{len(requests)} state-only requests")
    else:
        result = evaluate(read_rows(args.references), inputs, args.arms)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print({arm: dict(states=stats["verification_state_hits"],
                         decisions=sum(stats["reference_decision_hits"].values()), valid=stats["valid"])
               for arm, stats in result.items()})


if __name__ == "__main__":
    main()
