"""Development comparison using natural prefixes and one CPU rule verifier."""
import json
from pathlib import Path
import re
from statistics import mean

from tokenizers import Tokenizer

ROOT = Path("out/swe_alert_memory_pilot_v1")
TOKENIZER = Path("claim_sft_7b_reviewed_v2/adapter/tokenizer.json")
HISTORY_BUDGET = 704
CURRENT_BUDGET = 320
CASES = [
    ("modin-first", "out/long_swe_discovery_v1/packets/B20", 11, "TOLERATE", [11]),
    ("modin-stall", "out/long_swe_discovery_v1/packets/B20", 33, "ALERT", [11, 18, 26, 31, 33]),
    ("iot-finish", "out/long_swe_admission_v3/packets/L04/contrast_failure", 40, "ALERT", [39, 40]),
    ("iot-recovery", "out/long_swe_admission_v3/packets/L04/reference_success", 31, "PASS", [31]),
    ("serialization-recovery", "out/long_swe_discovery_v1/packets/B13", 35, "PASS", [35]),
]
EXIT = re.compile(r"\[Command finished with exit code (-?\d+)\]")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values), encoding="utf-8")


def clip(tokenizer, text, limit):
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return tokenizer.decode(ids[-limit:], skip_special_tokens=False)


def raw(step):
    return f"[{step['step_id']}] {step['tool']} {step['arguments_raw']}\n{step['observation'] or ''}\n{step['thought'] or ''}"


def card(step):
    observation = step["observation"] or ""
    exits = EXIT.findall(observation)
    errors = [line.strip() for line in observation.splitlines()
              if re.match(r"\s*\w*(Error|Exception):", line)]
    action = step["arguments"] or {}
    excerpt = observation[-240:] if exits else observation[:100]
    return (f"[{step['step_id']}] {step['tool']} {action.get('path', '')} "
            f"{str(action.get('command', ''))[:160]}\n"
            f"{errors[-1] if errors else ''} {excerpt}\n"
            f"{'[Command finished with exit code ' + exits[-1] + ']' if exits else ''}")


def verify(request):
    """A deterministic control using only exit and finish evidence in the input."""
    text = request["history"] + "\n" + request["current"]
    hits = []
    parts = re.split(r"(?m)^\[(\d+)\] ", text)
    for index in range(1, len(parts), 2):
        step, block = int(parts[index]), parts[index + 1]
        exits = EXIT.findall(block)
        if exits:
            hits.append((step, int(exits[-1])))
    streak = []
    for step, status in hits:
        if status == 0:
            streak.clear()
        else:
            streak.append(step)
    if len(streak) >= 3 or (streak and request["terminal"]):
        label = "ALERT"
    elif streak:
        label = "TOLERATE"
    else:
        label = "PASS"
    return {"id": request["id"], "arm": request["arm"], "decision": label,
            "evidence_steps": streak or ([hits[-1][0]] if hits else []),
            "issue_step": None}


def main():
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    requests, references = [], []
    for case, source, cutoff, label, evidence in CASES:
        directory = Path(source)
        instruction = json.loads((directory / "task.json").read_text(encoding="utf-8"))["instruction"]
        steps = [step for step in rows(directory / "steps.jsonl") if step["step_id"] <= cutoff]
        assert [step["step_id"] for step in steps] == list(range(1, cutoff + 1))
        assert all(step <= cutoff for step in evidence)
        references.append(dict(id=case, cutoff=cutoff, decision=label, evidence_steps=evidence,
                               source=source, reviewer="retrospective_ai_development"))
        final = steps[-1]
        # Keep the current ID and tool name even if the tail excerpt is clipped.
        visible_result = final["observation"] or final["thought"] or ""
        current = f"[{cutoff}] {final['tool']}\n" + clip(tokenizer, visible_result, CURRENT_BUDGET - 20)
        for arm, render in [("raw", raw), ("structured", card)]:
            history = clip(tokenizer, "\n".join(render(step) for step in steps[:-1]), HISTORY_BUDGET)
            request = dict(id=case, arm=arm, task=instruction, history=history, current=current,
                           terminal=final["record_kind"] == "terminal_control", cutoff=cutoff)
            request["history_tokens"] = len(tokenizer.encode(history, add_special_tokens=False).ids)
            request["current_tokens"] = len(tokenizer.encode(current, add_special_tokens=False).ids)
            assert request["history_tokens"] <= HISTORY_BUDGET and request["current_tokens"] <= CURRENT_BUDGET
            requests.append(request)
    predictions = [verify(request) for request in requests]
    expected = {ref["id"]: ref for ref in references}
    scores = {}
    for arm in ("raw", "structured"):
        selected = [p for p in predictions if p["arm"] == arm]
        scores[arm] = dict(agreement=sum(p["decision"] == expected[p["id"]]["decision"] for p in selected),
                           n=len(selected),
                           alert_hits=sum(p["decision"] == expected[p["id"]]["decision"] == "ALERT" for p in selected),
                           false_alerts=sum(p["decision"] == "ALERT" != expected[p["id"]]["decision"] for p in selected),
                           evidence_recall=mean(len(set(p["evidence_steps"]) & set(expected[p["id"]]["evidence_steps"]))
                                                / len(expected[p["id"]]["evidence_steps"]) for p in selected))
    write_rows(ROOT / "requests.jsonl", requests)
    write_rows(ROOT / "scoring_only" / "references.jsonl", references)
    write_rows(ROOT / "predictions.jsonl", predictions)
    (ROOT / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
