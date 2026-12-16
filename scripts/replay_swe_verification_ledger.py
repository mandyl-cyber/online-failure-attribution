"""Replay the scoped verification ledger on versioned SWE finish prefixes."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from segmenter.verification_ledger import Check, Requirement, VerificationLedger

PILOT = Path("pilot/swe_verification_ledger_v1")
SOURCE = Path("pilot/swe_completion_independent_v1")
REFERENCE = Path("pilot/swe_completion_field_audit_v1/scoring_only/references.jsonl")


def replay(trace, requirements):
    ledger = VerificationLedger(requirements)
    previous = None
    for step in trace:
        ledger.feed(step)
        current = ledger.snapshot()
        terminal = step["record_kind"] == "terminal_control"
        if terminal or current != previous:
            records = []
            for item in current:
                row = dict(item)
                for field in ("check", "last_observed_check"):
                    receipt = row[field]
                    row[field] = asdict(receipt) if receipt else None
                records.append(row)
            yield dict(step=step["step_id"], terminal=terminal, requirements=records)
        previous = current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contracts", type=Path, default=PILOT / "contracts.jsonl")
    parser.add_argument("--packets", type=Path, default=SOURCE / "packets")
    parser.add_argument("--references", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contracts = read_rows(args.contracts)
    references = {row["id"]: row for row in read_rows(args.references)}
    if len(contracts) != len(references) or {row["id"] for row in contracts} != references.keys():
        raise ValueError("Contracts and references must cover the same prefixes")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []
    for row in contracts:
        case, cutoff = row["id"].split(":")
        trace = read_rows(args.packets / case / "steps.jsonl")
        if trace[-1]["step_id"] != int(cutoff) or trace[-1]["record_kind"] != "terminal_control":
            raise ValueError(f"Expected the frozen terminal prefix {row['id']}")
        requirement = Requirement("acceptance", row["behavior"], tuple(row["paths"]),
                                  tuple(Check(**check) for check in row["checks"]))
        timeline = list(replay(trace, [requirement]))
        write_rows(args.out / f"{case}.jsonl", timeline)
        last = timeline[-1]["requirements"][0]
        cases.append(dict(id=row["id"], reference=references[row["id"]], result=last))
    report = {
        "cases": cases,
        "reference_decision_hits": sum(row["reference"]["decision"] == row["result"]["decision"] for row in cases),
        "reference_totals": {
            decision: sum(row["reference"]["decision"] == decision for row in cases)
            for decision in ("PASS", "ALERT", "UNJUDGEABLE")
        },
        "covered_terminal_checks": sum(row["result"]["last_observed_check"] is not None for row in cases),
        "model_calls": 0,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({key: value for key, value in report.items() if key != "cases"})


if __name__ == "__main__":
    main()
