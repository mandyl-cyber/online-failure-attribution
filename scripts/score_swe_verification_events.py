"""Score chronological verifier receipts against the development references."""
import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.build_swe_verification_blind import OUT, read_rows


def score(receipts, events, negatives, cases):
    indexed = {}
    for row in receipts:
        case, step = row["id"].split(":")
        step = int(step)
        if case not in cases or not 1 <= step <= cases[case]:
            raise ValueError(f"Unknown prefix: {row['id']}")
        key = (case, step)
        previous = indexed.get(key)
        if previous and previous["status"] == "ok" and row["status"] == "ok":
            raise ValueError(f"Duplicate valid receipt: {row['id']}")
        if previous is None or previous["status"] != "ok":
            indexed[key] = row

    per_event = []
    for event in events:
        case = event["case_id"]
        lower, upper = event["first_alert_interval"]
        onset = event["issue_first_visible_step"]
        end = event["recovery_step"] or cases[case] + 1
        window = range(lower, end)
        valid = [step for step in window
                 if indexed.get((case, step), {}).get("status") == "ok"]
        alerts = [step for step in range(onset, end)
                  if indexed.get((case, step), {}).get("status") == "ok"
                  and indexed[case, step].get("decision") == "ALERT"
                  and indexed[case, step].get("observed_type") == event["type"]]
        eligible = [step for step in alerts if step >= lower]
        first = eligible[0] if eligible else None
        status = ("timely" if first <= upper else "late") if first is not None else (
            "miss" if len(valid) == len(window) else "incomplete")
        per_event.append(dict(id=event["id"], scope=event["scoring_scope"], status=status,
                              first_alert=first, early_alerts=[step for step in alerts if step < lower],
                              delay_bounds=[max(0, first - upper), first - lower] if first is not None else None,
                              first_confirmed=first is not None and all(
                                  indexed.get((case, step), {}).get("status") == "ok"
                                  for step in range(lower, first)),
                              duplicate_alert_steps=max(0, len(eligible) - 1),
                              valid_window_prefixes=len(valid), window_prefixes=len(window)))

    per_negative = []
    for ref in negatives:
        row = indexed.get((ref["case_id"], ref["step"]), {})
        decision = row.get("decision") if row.get("status") == "ok" else None
        per_negative.append(dict(id=ref["id"], reference=ref["decision"],
                                 prediction=decision, false_alarm=decision == "ALERT"))
    valid_negatives = sum(row["prediction"] is not None for row in per_negative)
    false_alarms = sum(row["false_alarm"] for row in per_negative)
    scopes = {}
    for scope in sorted({row["scope"] for row in per_event}):
        counts = Counter(row["status"] for row in per_event if row["scope"] == scope)
        hits = counts["timely"] + counts["late"]
        resolved = hits + counts["miss"]
        scopes[scope] = dict(counts, total=resolved + counts["incomplete"],
                             recall=hits / resolved if resolved else None)
    evidence_status = Counter(row.get("evidence_status", "unreported")
                              for row in indexed.values() if row["status"] == "ok")
    alert_evidence_status = Counter(row.get("evidence_status", "unreported")
                                    for row in indexed.values()
                                    if row["status"] == "ok" and row.get("decision") == "ALERT")
    return dict(scopes=scopes, events=per_event, negatives=per_negative,
                evidence_status=dict(evidence_status), alert_evidence_status=dict(alert_evidence_status),
                expected_prefixes=sum(cases.values()), valid_prefixes=sum(
                    row["status"] == "ok" for row in indexed.values()),
                negative_false_alarms=false_alarms, valid_negative_prefixes=valid_negatives,
                negative_false_alarm_rate=false_alarms / valid_negatives if valid_negatives else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = {row["id"]: len(row["steps"]) for row in read_rows(OUT / "source_only/traces.jsonl")}
    references = OUT / "scoring_only"
    events = read_rows(references / "reference_events.jsonl")
    negatives = read_rows(references / "reference_negative_prefixes.jsonl")
    rows = [row for path in args.predictions for row in read_rows(path)]
    result = {arm: score([row for row in rows if row["arm"] == arm], events, negatives, cases)
              for arm in sorted({row["arm"] for row in rows})}
    if not result:
        parser.error("No prediction receipts found.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
