"""Compare isolated runs with the same observed steps and checkpoints."""
import argparse
import json
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.report_swe_live_memory_pilot import report
from scripts.run_swe_live_memory_pilot import ARMS, SELECTIVE


def compare(inputs, references=()):
    results, decisions = {}, {}
    common = None
    arms = (*ARMS, SELECTIVE) if len(inputs) == 4 else ARMS
    for arm, rows in zip(arms, inputs, strict=True):
        if {r["arm"] for r in rows if r["kind"] == "call"} != {arm}:
            raise ValueError(f"Expected one isolated {arm} run")
        trace = [(r["task"], r["record"]) for r in rows if r["kind"] == "observed_step"]
        checks = [(r["step"], r["terminal"], r["triggers"]) for r in rows if r["kind"] == "checkpoint"]
        if common is None:
            common = (trace, checks)
        elif common != (trace, checks):
            raise ValueError(f"Different observations or checkpoint schedule in {arm}")
        summary, packets = report(rows, references)
        entry = summary["arms"][arm]
        phases = entry["phases"].values()
        for field in ("prompt_tokens", "completion_tokens"):
            entry[f"total_{field}"] = sum(r[field] for r in phases)
        entry["token_usage_complete"] = all(r["calls"] == r["usage_reported"] for r in phases)
        decisions[arm] = {r["step"]: r.get("decision", "INVALID")
                          for r in rows if r["kind"] == "decision"}
        results[arm] = entry
    baseline = results[ARMS[0]]
    for entry in results.values():
        if entry["token_usage_complete"] and baseline["token_usage_complete"]:
            entry["extra_total_tokens_vs_raw"] = sum(
                entry[field] - baseline[field] for field in ("total_prompt_tokens", "total_completion_tokens"))
    disagreements = []
    for step, terminal, triggers in common[1]:
        verdicts = {arm: decisions[arm].get(step, "MISSING") for arm in arms}
        if len(set(verdicts.values())) > 1:
            disagreements.append(dict(step=step, terminal=terminal, triggers=triggers, decisions=verdicts))
    return dict(checkpoints=len(common[1]), adjudicated_checkpoints=len(references),
                arms=results, decision_disagreements=disagreements), packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument("--" + arm.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--selective-memory", type=Path)
    parser.add_argument("--refs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = (*ARMS, SELECTIVE) if args.selective_memory else ARMS
    result, packets = compare([read_rows(getattr(args, arm)) for arm in arms],
                              read_rows(args.refs) if args.refs else ())
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "blind_checkpoints.jsonl", packets)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {result['checkpoints']} matched checkpoints across {len(arms)} isolated runs.")


if __name__ == "__main__":
    main()
