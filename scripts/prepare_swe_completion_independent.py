"""Build the frozen three-arm SWE finish-prefix replay."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from scripts.audit_swe_auto_coverage import extract, production_edit, remember_script
from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_verification_replay import clip_step, history_for, render, tokens

PILOT = Path("pilot/swe_completion_independent_v1")
ARMS = ("raw_history", "reviewed_evidence", "automatic_evidence")


def automated_record(trace):
    scripts = {}
    last = None
    edit = None
    for step in trace:
        if receipt := extract(step, scripts):
            last = (step, receipt)
        remember_script(step, scripts)
        if production_edit(step):
            edit = step["step_id"]
    if last is None:
        return [], "No verification invocation recognized."
    step, receipt = last
    number = step["step_id"]
    sources = [*receipt["script_version_steps"], number]
    status = f"Observed invocation: {receipt['entry']} {receipt['targets']}; exit code: {receipt['exit_code']}."
    if edit is not None and edit > number:
        sources.append(edit)
        status += f" A source edit was observed at step {edit} after this run."
    output = (step["observation"] or "").split("[Python Interpreter:", 1)[0]
    lines = output.strip().splitlines()
    return sorted(set(sources)), status + "\n" + "\n".join(lines[-8:])


def build(tokenizer, pilot):
    inventory = read_rows(pilot / "inventory.jsonl")
    reviewed = {row["id"]: row for row in read_rows(pilot / "reviewed_facts.jsonl")}
    if len({row["task_id"] for row in inventory}) != len(inventory):
        raise ValueError("Expected one prefix per task")
    if len(reviewed) != len(inventory):
        raise ValueError("Reviewed evidence does not match selected tasks")
    for item in inventory:
        packet = pilot / "packets" / item["id"]
        for filename, digest in item["hashes"].items():
            if hashlib.sha256((packet / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Source hash mismatch: {packet / filename}")
        trace = read_rows(packet / "steps.jsonl")
        cutoff = item["cutoff"]
        if [step["step_id"] for step in trace] != list(range(1, cutoff + 1)):
            raise ValueError(f"Unexpected step sequence: {packet}")
        if trace[-1]["record_kind"] != "terminal_control":
            raise ValueError(f"Missing terminal action: {packet}")
        ident = f"{item['id']}:{cutoff}"
        task = json.loads((packet / "task.json").read_text(encoding="utf-8"))["instruction"]
        current = clip_step(tokenizer, render(trace[-1], False), 640)
        history = history_for(tokenizer, [render(step, False) for step in trace[:-1]], 900)
        common = dict(id=ident, task=task, current=current, terminal=True, history=history,
                      require_event_type=True, completion_check=True, allow_unjudgeable=True)
        yield dict(common, arm=ARMS[0], evidence_tokens=0)
        fact = reviewed[ident]
        for arm, (sources, observation) in zip(
                ARMS[1:], ((fact["steps"], fact["observation"]), automated_record(trace[:-1]))):
            if any(type(source) is not int or not 1 <= source < cutoff for source in sources):
                raise ValueError(f"Source outside pre-finish trajectory: {ident}")
            evidence = clip_step(tokenizer, f"Source steps: {sources}\nObservation: {observation}", 300)
            yield dict(common, arm=arm, completion_coverage=evidence, visible_step_ids=sources,
                       evidence_tokens=len(tokens(tokenizer, evidence)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=PILOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(build(Tokenizer.from_file(str(args.tokenizer)), args.pilot))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, rows)
    print(f"{len(rows)} frozen requests for {len(rows) // len(ARMS)} finish prefixes")


if __name__ == "__main__":
    main()
