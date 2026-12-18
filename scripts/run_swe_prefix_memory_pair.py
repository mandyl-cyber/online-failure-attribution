"""Replay recent raw memory and pair it with existing selective-memory runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.report_swe_live_memory_pilot import report


def trace(rows):
    return ([(row["step"], row["task"], row["record"]) for row in rows
             if row["kind"] == "observed_step"],
            [(row["step"], row["terminal"], row["triggers"]) for row in rows
             if row["kind"] == "checkpoint"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--selective-batch", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--delay", type=float, default=5)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and not args.tokenizer:
        parser.error("--tokenizer is required for replay")
    args.out.mkdir(parents=True, exist_ok=True)
    pairs, summaries = [], {}
    for item in read_rows(args.cohort):
        case, packet = item["case"], Path(item["packet"])
        selective = read_rows(args.selective_batch / case / "selective.jsonl")
        observed, checks = trace(selective)
        if not observed or not checks or not checks[-1][1]:
            raise ValueError(f"Incomplete selective trace for {case}")
        if args.prepare_only:
            continue
        log = args.out / case / "recent_raw.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        if not log.exists():
            subprocess.run([sys.executable, "-u", "-m", "scripts.run_swe_live_memory_pilot",
                            str(packet / "steps.jsonl"), "--normalized-task", str(packet / "task.json"),
                            "--tokenizer", str(args.tokenizer), "--arm", "recent_raw",
                            "--model", args.model, "--port", str(args.port),
                            "--replay-step-delay", str(args.delay), "--out", str(log)], check=True)
        raw = read_rows(log)
        if trace(raw) != (observed, checks):
            raise ValueError(f"Unmatched observed steps or checkpoint schedule for {case}")
        runs = {"recent_raw": raw, "selective_memory": selective}
        decisions = {}
        summaries[case] = {}
        for arm, rows in runs.items():
            if not any(row["kind"] == "session_end" and row["terminal"] for row in rows):
                raise ValueError(f"Incomplete {arm} replay for {case}")
            receipts = [row for row in rows if row["kind"] == "decision" and row["arm"] == arm]
            decisions[arm] = {row["step"]: row for row in receipts}
            if len(receipts) != len(checks) or set(decisions[arm]) != {step for step, _, _ in checks}:
                raise ValueError(f"Unmatched {arm} decisions for {case}")
            summaries[case][arm] = report(rows, ())[0]["arms"][arm]
        pairs.extend(dict(case=case, cutoff=step, terminal=terminal, triggers=triggers,
                          decisions={arm: values[step] for arm, values in decisions.items()})
                     for step, terminal, triggers in checks)
        write_rows(args.out / "paired_decisions.jsonl", pairs)
        (args.out / "costs.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"Preflight complete" if args.prepare_only else f"Paired {len(pairs)} checkpoints")


if __name__ == "__main__":
    main()
