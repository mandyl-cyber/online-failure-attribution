"""Prepare causal history arms and score first alerts on reviewed episode windows."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.run_swe_alert_memory_labels import LABELS, read_rows
from scripts.run_swe_alert_memory_pilot import TOKENIZER, card, clip, raw, verify, write_rows

TIMING = Path("pilot/swe_taxonomy_annotation_v1/timing")
PILOT = Path("pilot/swe_alert_timing_eval_v1")
ARMS = ("raw", "structured", "key_evidence")
HISTORY = 704
CURRENT = 320
# Expert-selected checkpoints for an evidence availability diagnostic.
# Selection is fixed per episode, and the online slice filters future IDs.
KEY_STEPS = {
    "modin-stall": (9, 11, 13, 14, 17, 18, 25, 26, 30, 31, 32, 33),
    "iot-recovery": (28, 29, 30, 31),
    "iot-finish": (16, 17, 25, 34, 38, 39, 40),
}
EVENTS = {
    "modin_early_policy": ("modin-stall", 14, 33, False),
    "modin_confirmed_policy": ("modin-stall", 31, 33, True),
    "iot_completion": ("iot-finish", 40, 40, True),
    "iot_recovery": ("iot-recovery", None, 31, False),
}


def prepare(pilot):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    requests = []
    for row in read_rows(TIMING / "prefixes.jsonl"):
        episode = row["episode"]
        cutoff = row["cutoff"]
        steps = row["steps"]
        if [s["step_id"] for s in steps] != list(range(1, cutoff + 1)):
            raise ValueError(f"Invalid causal prefix: {row['id']}")
        last = steps[-1]
        visible = last["observation"] or last["thought"] or ""
        current = f"[{cutoff}] {last['tool']}\n" + clip(tokenizer, visible, CURRENT - 20)
        terminal = last["record_kind"] == "terminal_control"
        for arm in ARMS:
            history_steps = steps[:-1]
            if arm == "key_evidence":
                history_steps = [s for s in history_steps if s["step_id"] in KEY_STEPS[episode]]
                history = "\n".join(card(s) for s in history_steps)
            else:
                render = raw if arm == "raw" else card
                history = clip(tokenizer, "\n".join(render(s) for s in history_steps), HISTORY)
            tokens = len(tokenizer.encode(history).ids)
            if (arm != "key_evidence" and tokens > HISTORY) or len(tokenizer.encode(current).ids) > CURRENT:
                raise ValueError(f"Over budget: {row['id']}/{arm}")
            requests.append(dict(id=row["id"], arm=arm, task=row["task"], history=history,
                                 current=current, terminal=terminal, cutoff=cutoff,
                                 history_tokens=tokens))
    refs = read_rows(TIMING / "scoring_only" / "ai_references.jsonl")
    write_rows(pilot / "requests.jsonl", requests)
    # Compatibility with the shared label runner's checkpoint-level summary.
    write_rows(pilot / "scoring_only" / "references.jsonl", refs)
    return requests


def score_events(requests, predictions):
    keys = {(q["id"], q["arm"]) for q in requests}
    actual = {(r["id"], r["arm"]): r for r in predictions}
    if len(keys) != len(requests) or len(actual) != len(predictions) or keys != actual.keys():
        raise ValueError("Expected exactly one prediction per frozen request")
    if any(r["decision"] not in LABELS for r in predictions):
        raise ValueError("Invalid decision")
    result = []
    for arm in ARMS:
        for event, (episode, start, end, ambiguous_early) in EVENTS.items():
            steps = sorted(q["cutoff"] for q in requests if q["arm"] == arm
                           and q["id"].rsplit(":", 1)[0] == episode)
            if not steps or steps != list(range(steps[0], end + 1)):
                raise ValueError(f"Incomplete coverage: {arm}/{event}")
            alerts = [t for t in steps if actual[(f"{episode}:{t}", arm)]["decision"] == "ALERT"]
            early = [t for t in alerts if start is not None and t < start]
            hit = next((t for t in alerts if start is not None and t >= start), None)
            result.append(dict(arm=arm, event=event, first_alert=alerts[0] if alerts else None,
                               first_in_window=hit, delay_steps=hit-start if hit is not None else None,
                               early_alerts=early, recovery_false_alert=bool(alerts) if start is None else None,
                               early_alert_scope_ambiguous=ambiguous_early))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/swe_alert_timing_eval_v1"))
    args = parser.parse_args()
    requests = read_rows(args.pilot / "requests.jsonl") if args.predictions else prepare(args.pilot)
    predictions = read_rows(args.predictions) if args.predictions else [verify(q) for q in requests]
    if args.predictions:
        from scripts.run_swe_alert_memory_labels import messages
        receipts = {(r["id"], r["arm"]): r for r in predictions}
        for q in requests:
            fingerprint = hashlib.sha256(json.dumps(messages(q), ensure_ascii=False).encode()).hexdigest()
            if receipts.get((q["id"], q["arm"]), {}).get("prompt_sha256") != fingerprint:
                raise ValueError(f"Missing or mismatched prompt receipt for {q['id']}/{q['arm']}")
    result = score_events(requests, predictions)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.predictions:
        write_rows(args.out / "rule_predictions.jsonl", predictions)
    (args.out / ("qwen_event_scores.json" if args.predictions else "rule_event_scores.json")).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    for row in result:
        print(row)


if __name__ == "__main__":
    main()
