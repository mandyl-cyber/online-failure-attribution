"""Build paired causal replay requests without opening the scoring references."""
import argparse
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import OUT, read_rows, write_rows


def render(step, structured):
    observation = str(step["observation"] or "")
    if structured:
        observation = re.sub(r"\x1b\[[0-9;]*m", "", observation)
        observation = re.sub(r"\[Python Interpreter: [^\n]*\]", "", observation)
        observation = re.sub(r"(?m)^root@[^\n]*", "", observation)
    action = json.dumps(step["arguments"], ensure_ascii=False, sort_keys=True)
    thought = step["thought"] or ""
    if structured:
        body = f"Action ({step['tool']}): {action}\nObservation: {observation}\nThought: {thought}"
    else:
        body = "\n".join((step["tool"], action, observation, thought))
    return f"[{step['step_id']}] {body}"


def tokens(tokenizer, value):
    return tokenizer.encode(value, add_special_tokens=False).ids


def clip_step(tokenizer, rendered, budget):
    ids = tokens(tokenizer, rendered)
    if len(ids) <= budget:
        return rendered
    head = budget // 2
    tail = budget - head - 12
    if tail < 1:
        raise ValueError("Too little room for a clipped step.")
    clipped = tokenizer.decode(ids[:head]) + "\n[clipped]\n" + tokenizer.decode(ids[-tail:])
    if len(tokens(tokenizer, clipped)) > budget:
        raise ValueError("Clipped step exceeds token budget.")
    return clipped


def history_for(tokenizer, records, budget):
    selected = []
    for record in reversed(records):
        available = budget - len(tokens(tokenizer, "\n".join(selected)))
        if available < 40:
            break
        block = clip_step(tokenizer, record, available - 4)
        candidate = [block, *selected]
        if len(tokens(tokenizer, "\n".join(candidate))) > budget:
            break
        selected = candidate
    return "\n".join(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Qwen tokenizer.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    requests = []
    for trace in read_rows(OUT / "source_only/traces.jsonl"):
        task = trace["task"] + "\nAcceptance criterion: " + trace["acceptance"]["condition"]
        histories = {arm: [] for arm in ("raw", "structured")}
        for step in trace["steps"]:
            current = clip_step(tokenizer, render(step, False), 640)
            for arm, records in histories.items():
                history = history_for(tokenizer, records, 1200)
                requests.append(dict(id=f"{trace['id']}:{step['step_id']}", arm=arm, task=task,
                                     current=current, terminal=step["record_kind"] == "terminal_control",
                                     history=history, history_tokens=len(tokens(tokenizer, history)),
                                     require_event_type=True))
                records.append(render(step, arm == "structured"))
    write_rows(args.out, requests)
    print({"requests": len(requests), "history_budget": 1200, "current_budget": 640})


if __name__ == "__main__":
    main()
