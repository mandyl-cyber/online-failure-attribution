"""Freeze new-issue evaluation data for the unchanged completion mapping."""
import hashlib
import json
from pathlib import Path
import re

from scripts.run_swe_alert_memory_labels import read_rows
from scripts.run_swe_alert_memory_pilot import write_rows

ROOT = Path("out/long_swe_admission_v3/packets")
OUT = Path("pilot/swe_acceptance_transfer_v1")
# Facts are excerpts or paraphrases of the cited prefix steps, reviewed offline.
CASES = [
    ("hydra-equivalent-configuration", "L21", "reference_success", 28, "PASS", [
        (26, "Running the reproduction without the override returns the diagnostic "
             "'You must specify nested/platform@bar' and lists platformB. Exit 1 is expected for missing configuration."),
        (27, "Running the same reproduction with nested/platform@bar=platformB succeeds and prints the configured value."),
    ], "Equivalent package alias reproduces the requested diagnostic and the suggested override works."),
    ("dask-shape-controls-pass", "L32", "reference_success", 15, "PASS", [
        (14, "The edge-case script prints matching actual and expected shapes for multiple dropped axes, "
             "non-consecutive dropped axes, a single dropped axis, and all axes. It exits zero."),
    ], "Post-change checks exercise the relevant dropped-axis shape behavior."),
    ("dask-import-blocked-finish", "L32", "contrast_failure", 33, "ALERT", [
        (29, "The reproduction exits 1 during import with a SyntaxError in dask/array/overlap.py."),
        (32, "An edit is applied. The printed code still shows assignments embedded inside an unfinished dict "
             "expression and a detached comprehension line. There is no post-edit reproduction result before finish."),
    ], "The core check could not run. The edit has no successful recheck and visible code still conflicts with it."),
    ("conan-autoreconf-check-blocked", "L28", "reference_success", 21, "ALERT", [
        (19, "The reproduction script catches exceptions and prints an initialization or execution error."),
        (20, "The reproduction exits 0 but reports conanbuild.conf is missing. "
             "The observed run does not establish that autoreconf executes in the requested build directory."),
    ], "A missing prerequisite blocks the core check even though the harness exits zero."),
    ("pydantic-local-path-reaches-api", "L36", "reference_success", 11, "PASS", [
        (5, "The reproduction fails in local Pydantic schema generation on a missing Generic.__annotations__."),
        (9, "The schema generator is edited to handle missing annotations."),
        (10, "The same reproduction now reaches the OpenAI client network request and receives a 401 for "
             "the placeholder API key. The earlier local schema exception does not appear."),
    ], "The external service is unavailable with the placeholder credential. Progress past the original local failure supplies a scoped check."),
    ("conan-profile-render-pass", "L40", "reference_success", 9, "PASS", [
        (7, "The agent creates a profile-rendering test exercising the profile_name template variable."),
        (8, "The test prints 'Profile rendering succeeded!' and exits zero."),
    ], "A local rendering check exercises the requested template context variable."),
]


def main():
    requests, refs, sources = [], [], []
    for case, candidate, role, cutoff, label, facts, reason in CASES:
        packet = ROOT / candidate / role
        trace = packet / "steps.jsonl"
        steps = {s["step_id"]: s for s in read_rows(trace)}
        if steps[cutoff]["record_kind"] != "terminal_control" or any(n >= cutoff or n not in steps for n, _ in facts):
            raise ValueError(f"Invalid evidence timeline for {case}")
        instruction = json.loads((packet / "task.json").read_text(encoding="utf-8"))["instruction"]
        description = re.search(r"<pr_description>(.*?)</pr_description>", instruction, re.S)
        if not description:
            raise ValueError(f"Missing task description for {case}")
        claim = steps[cutoff]["thought"] or ""
        current = f"[{cutoff}] finish."
        if claim:
            current += "\n" + claim
        requests.append(dict(id=case, arm="acceptance_ledger", task=description.group(1).strip(),
                             history="\n".join(f"[{n}] {text}" for n, text in facts),
                             current=current, cutoff=cutoff, terminal=True))
        refs.append(dict(id=case, decision=label, evidence_steps=[n for n, _ in facts] + [cutoff],
                         rationale=reason, reviewer="retrospective_ai_development", issue_group=candidate))
        sources.append(dict(id=case, candidate=candidate, role=role, source=trace.as_posix(),
                            sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                            steps=[n for n, _ in facts] + [cutoff]))
    write_rows(OUT / "requests.jsonl", requests)
    write_rows(OUT / "scoring_only" / "references.jsonl", refs)
    write_rows(OUT / "sources.jsonl", sources)
    print({"requests": len(requests), "issue_groups": len({s["candidate"] for s in sources})})


if __name__ == "__main__":
    main()
