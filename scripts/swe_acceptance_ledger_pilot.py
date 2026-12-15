"""Freeze an acceptance-evidence comparison and verify returned predictions."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.build_swe_completion_gate_pilot import OUT as PRIOR
from scripts.run_swe_alert_memory_labels import LABELS, messages, read_rows
from scripts.run_swe_alert_memory_pilot import write_rows

PILOT = Path("pilot/swe_acceptance_ledger_v1")
ARMS = ("control", "flat_evidence", "acceptance_ledger")
FIELDS = ("Task requirement", "Last relevant visible change",
          "Latest relevant observed check", "Check coverage")
CREATE = "create_thing should return thingId along with the existing fields."
CREATE_CHANGE = "[30] The backend return is edited to include the ID."
LIST = (
    "The core request is thingId in create_thing. The issue also mentions list_things as a confirming path.",
    "The agent reads code at steps 35–37; no newer correction for this failed list check is shown before finishing.",
    "[38,39] The list assertion fails with KeyError: thingId and exits 1 on both runs.",
    "The observed failure concerns list_things. It does not establish whether create_thing fails.",
)
EVIDENCE = {
    "repair-continues": (
        CREATE, CREATE_CHANGE,
        "[28] The create check fails with a tuple-unpacking error, before the edit at step 30.",
        "No check of the create path after step 30 is visible at this cutoff.",
    ),
    "finish-after-local-pass": (
        CREATE, CREATE_CHANGE,
        "[31] After the edit, the create reproduction prints a ThingId and exits 0.",
        "The reproduction covers create_thing. It does not assert a list_things result.",
    ),
    "finish-with-failed-check": LIST,
    "iot-finish-long-context": LIST,
    "mypy-finish-with-different-fixture": (
        "Fix the incremental crash reported for a re-exported name originating from module __getattr__.",
        "[15] The reproduction fixture is changed to explicitly declare class A.",
        "[16–18] The changed fixture passes on three runs. [6] The earlier fixture emitted type diagnostics.",
        "The passing fixture explicitly defines A. The visible checks do not demonstrate the original re-export crash.",
    ),
}


def prepare():
    originals = read_rows(PRIOR / "requests.jsonl")
    references = read_rows(PRIOR / "scoring_only" / "references.jsonl")
    ids = {row["id"] for row in originals}
    if ids != EVIDENCE.keys() or ids != {row["id"] for row in references} or len(originals) != len(ids):
        raise ValueError("Frozen inputs do not match the reviewed evidence")
    requests = []
    for row in originals:
        row = {key: value for key, value in row.items() if key != "history_tokens"}
        facts = EVIDENCE[row["id"]]
        flat = " ".join(f"{field}: {value}" for field, value in zip(FIELDS, facts))
        ledger = "\n".join(f"{field}: {value}" for field, value in zip(FIELDS, facts))
        for arm, evidence in zip(ARMS, ("", flat, ledger)):
            history = row["history"]
            if evidence:
                history += "\n\nAcceptance evidence:\n" + evidence
            requests.append({**row, "history": history, "arm": arm})
    write_rows(PILOT / "requests.jsonl", requests)
    write_rows(PILOT / "scoring_only" / "references.jsonl", references)
    print(f"{len(originals)} inputs, {len(requests)} requests")


def compare(path):
    requests = {(r["id"], r["arm"]): r for r in read_rows(PILOT / "requests.jsonl")}
    receipts = {}
    model_paths = set()
    for row in read_rows(path):
        key = row["id"], row["arm"]
        if key not in requests or key in receipts or row["decision"] not in LABELS:
            raise ValueError(f"Invalid receipt: {key}")
        prompt = messages(requests[key], "completion_gate")
        digest = hashlib.sha256(json.dumps(prompt, ensure_ascii=False).encode()).hexdigest()
        if row["prompt_sha256"] != digest:
            raise ValueError(f"Prompt mismatch: {key}")
        receipts[key] = row["decision"]
        model_paths.add(row["model_path"])
    if receipts.keys() != requests.keys() or len(model_paths) != 1:
        raise ValueError("Incomplete results or mixed model paths")
    references = read_rows(PILOT / "scoring_only" / "references.jsonl")
    result = [dict(id=r["id"], reference=r["decision"],
                   **{arm: receipts[r["id"], arm] for arm in ARMS}) for r in references]
    print(json.dumps(result, indent=2, ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.predictions:
        compare(args.predictions)
    else:
        prepare()


if __name__ == "__main__":
    main()
