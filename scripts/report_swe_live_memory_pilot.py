"""Summarize timing and export prediction-blind checkpoint review packets."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.run_swe_live_memory_pilot import ARMS, SELECTIVE


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": values[math.ceil(p * len(values) / 100) - 1] if values else None
            for p in (50, 95, 99)}


def report(rows, references=()):
    steps = []
    packets = []
    for row in rows:
        if row["kind"] == "observed_step":
            steps.append(row["record"])
            task = row["task"]
        elif row["kind"] == "checkpoint":
            packets.append(dict(step=row["step"], terminal=row["terminal"], task=task, prefix=list(steps)))
    arms = {}
    planned = {row["step"] for row in packets}
    gold = {row["step"]: row["decision"] for row in references}
    if len(gold) != len(references) or not gold.keys() <= planned or any(
            row["review_status"] != "adjudicated" for row in references):
        raise ValueError("Expected unique adjudicated references for observed checkpoints")
    names = (*ARMS, SELECTIVE) if any(r.get("arm") == SELECTIVE for r in rows) else ARMS
    for arm in names:
        calls = [row for row in rows if row["kind"] == "call" and row["arm"] == arm]
        decisions = [row for row in rows if row["kind"] == "decision" and row["arm"] == arm]
        phases = {}
        for phase in ("structure", "verify"):
            selected = [row for row in calls if row["phase"] == phase]
            phases[phase] = dict(
                calls=len(selected), queue_ms=percentiles(row["queue_ms"] for row in selected),
                service_ms=percentiles(row["service_ms"] for row in selected),
                estimated_message_tokens=sum(row["estimated_message_tokens"] for row in selected),
                usage_reported=sum(bool(row["usage"]) for row in selected),
                prompt_tokens=sum(row["usage"].get("prompt_tokens", 0) for row in selected),
                completion_tokens=sum(row["usage"].get("completion_tokens", 0) for row in selected))
        alarms = [row for row in decisions if row.get("decision") == "ALERT"]
        arms[arm] = dict(phases=phases, decisions=dict(Counter(
            row.get("decision", "INVALID") for row in decisions)),
            observation_to_decision_ms=percentiles((row["at"] - row["available_at"]) * 1000
                                                  for row in decisions if row["status"] == "ok"),
            first_alert_step=min((row["step"] for row in alarms), default=None))
        arms[arm]["valid_checks_using_memory"] = sum(
            row["status"] == "ok" and row.get("memory_version") is not None
            and row.get("memory_sources", 0) > 0 for row in decisions)
        if gold:
            predicted = {row["step"]: row.get("decision") for row in decisions if row["status"] == "ok"}
            counts = Counter((label, predicted.get(step, "MISSING_OR_INVALID")) for step, label in gold.items())
            arms[arm]["checkpoint_confusion"] = [
                dict(reference=label, prediction=pred, count=n) for (label, pred), n in sorted(counts.items())]
    seals = {row["step"]: row["at"] for row in rows if row["kind"] == "seal"}
    for arm in names[1:]:
        publications = [row for row in rows if row["kind"] == "publication" and row["arm"] == arm]
        arms[arm]["seal_to_publication_ms"] = percentiles(
            (row["at"] - seals[row["step"]]) * 1000 for row in publications)
        arms[arm]["published_windows"] = len(publications)
        arms[arm]["failed_publications"] = sum(row["kind"] == "publication_failed" and row["arm"] == arm
                                               for row in rows)
        skipped = sum(row["kind"] == "structure_skipped" and row["arm"] == arm for row in rows)
        if arm == SELECTIVE:
            arms[arm]["skipped_windows"] = skipped
    return dict(checkpoints=len(packets), seals=len(seals), arms=arms), packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--references", type=Path, help="Optional checkpoint review JSONL, keyed by step")
    parser.add_argument("--require-memory-use", action="store_true",
                        help="Fail unless each memory arm published and a later valid check read it")
    args = parser.parse_args()
    summary, packets = report(read_rows(args.log), read_rows(args.references) if args.references else ())
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "blind_checkpoints.jsonl", packets)
    (args.out / "timing.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.require_memory_use:
        failures = [arm for arm in ARMS[1:] if not (
            summary["arms"][arm]["published_windows"] and summary["arms"][arm]["valid_checks_using_memory"])]
        if failures:
            parser.exit(1, "No valid check consumed published memory: " + ", ".join(failures) + "\n")
        print("Memory-use smoke check passed for both memory arms.")


if __name__ == "__main__":
    main()
