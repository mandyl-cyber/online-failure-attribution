"""Prepare natural SWE review cases and display one chronological prefix."""
import argparse
import hashlib
import json
from pathlib import Path


SOURCE = Path("out/long_swe_admission_v3/packets")
OUT = Path("pilot/swe_verification_blind_v1")
# Conditions come from the issue text. Source roles are collection metadata.
CASES = (
    ("L11", "reference_success", "EventBridge rule doesn't match null value",
     "The reported event with a present null field matches the pattern and reaches the rule target in the local reproduction."),
    ("L13", "contrast_failure", "Regression in 0.930 - Slots",
     "Under Python 3.10 and strict checking, the reported generic dataclass using slots=True passes without the false duplicate-slots diagnostic."),
    ("L14", "reference_success", "nanmin & nanmax",
     "Compute both nanmin and nanmax for the reported scalar cases and obtain the corresponding scalar value without an unsized-object error."),
    ("L15", "contrast_failure", "Use fully qualified types",
     "The mismatched SupportsIndex assertion diagnostics show both qualified names, distinguishing typing_extensions.SupportsIndex from typing.SupportsIndex."),
    ("L17", "reference_success", "dataset call, lazy=True ignored",
     "The reported Compose(lazy=True) retains its configured lazy execution behavior through Dataset indexing, as demonstrated by traceable execution output or a regression assertion."),
    ("L18", "contrast_failure", "Make `pixelshuffle` scriptable",
     "torch.jit.script(pixelshuffle) completes successfully on the repository implementation."),
    ("L19", "reference_success", "--precision argument has no effect",
     "For the reported small nonzero values, changing --precision changes displayed precision when default formatting loses information. Record the chosen decimal or scientific notation separately."),
    ("L25", "contrast_failure", "Delete the Output-Files by checkout",
     "Run the described branch transition and dvc checkout; the generated someout.txt is absent on the branch that does not track the output."),
)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def build():
    traces, source_index, review = [], [], []
    for number, (issue, role, anchor, condition) in enumerate(CASES, start=1):
        case = f"V{number:02}"
        packet = SOURCE / issue / role
        source = packet / "steps.jsonl"
        task_file = packet / "task.json"
        task = json.loads(task_file.read_text(encoding="utf-8"))["instruction"]
        issue_text = task.split("<pr_description>", 1)[1].split("</pr_description>", 1)[0]
        if anchor not in issue_text:
            raise ValueError(f"Missing task anchor for {issue}: {anchor}")
        steps = read_rows(source)
        fields = ("step_id", "record_kind", "tool", "arguments", "observation", "thought")
        if [step["step_id"] for step in steps] != list(range(1, len(steps) + 1)):
            raise ValueError(f"Non-contiguous steps for {issue}")
        traces.append(dict(id=case, task=task, acceptance=dict(anchor=anchor, condition=condition),
                           steps=[{field: step[field] for field in fields} for step in steps]))
        source_index.append(dict(id=case, issue=issue, role=role, source=source.as_posix(),
                                 sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                 task_sha256=hashlib.sha256(task_file.read_bytes()).hexdigest(),
                                 observed_tool_steps=sum(step["record_kind"] != "terminal_control" for step in steps),
                                 necessary_actions=None, long_horizon="unconfirmed"))
        for step in steps:
            review.append(dict(id=f"{case}:{step['step_id']}", coverage=None, decision=None,
                               observed_type=None, issue_steps=[], evidence_steps=[], recovery_state=None,
                               first_alertable_step=None, rationale=None, reviewed=False))
    write_rows(OUT / "source_only" / "traces.jsonl", traces)
    write_rows(OUT / "source_only" / "inventory.jsonl", source_index)
    form = OUT / "review_template.jsonl"
    if form.exists():
        if [row["id"] for row in read_rows(form)] != [row["id"] for row in review]:
            raise ValueError("Review template IDs changed.")
    else:
        write_rows(form, review)
    print({"issues": len(traces), "prefixes": len(review),
           "terminal_controls": sum(row["record_kind"] == "terminal_control"
                                    for trace in traces for row in trace["steps"])})


def show_prefix(value, parser):
    case, separator, cutoff = value.partition(":")
    trace = next((row for row in read_rows(OUT / "source_only" / "traces.jsonl") if row["id"] == case), None)
    if not separator or not cutoff.isascii() or not cutoff.isdecimal() or trace is None:
        parser.error("Expected a review ID such as V01:1.")
    limit = int(cutoff)
    if not 1 <= limit <= len(trace["steps"]):
        parser.error("Step outside the available prefix range.")
    print(json.dumps(dict(id=value, task=trace["task"], acceptance=trace["acceptance"],
                          steps=trace["steps"][:limit]), ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", help="Print task, acceptance criterion, and observed steps through this ID.")
    args = parser.parse_args()
    if args.prefix:
        show_prefix(args.prefix, parser)
    else:
        build()
