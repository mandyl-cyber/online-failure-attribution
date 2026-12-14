"""Verify and compare both policy runs on the frozen completion pilot."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.build_swe_completion_gate_pilot import OUT
from scripts.run_swe_alert_memory_labels import LABELS, messages, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("completion_gate", type=Path)
    args = parser.parse_args()
    inputs = {(r["id"], r["arm"]): r for r in read_rows(OUT / "requests.jsonl")}
    refs = {r["id"]: r["decision"] for r in read_rows(OUT / "scoring_only/references.jsonl")}
    decisions, model_paths = {}, set()
    for policy in ("baseline", "completion_gate"):
        rows = read_rows(getattr(args, policy))
        decisions[policy] = {}
        for row in rows:
            key = (row["id"], row["arm"])
            fingerprint = hashlib.sha256(json.dumps(messages(inputs[key], policy), ensure_ascii=False).encode()).hexdigest()
            if (key in decisions[policy] or row["decision"] not in LABELS
                    or row["prompt_sha256"] != fingerprint):
                raise ValueError(f"Invalid receipt {policy}/{key}")
            model_paths.add(row["model_path"])
            decisions[policy][key] = row["decision"]
        if decisions[policy].keys() != inputs.keys():
            raise ValueError(f"Incomplete receipts for {policy}")
    if len(model_paths) != 1:
        raise ValueError("Model paths differ between the policy runs")
    comparison = [dict(id=key[0], reference=refs[key[0]],
                       **{policy: output[key] for policy, output in decisions.items()}) for key in inputs]
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
