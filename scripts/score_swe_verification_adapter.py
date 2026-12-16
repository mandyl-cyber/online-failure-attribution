"""Compare base and adapter outputs on the same adjudicated development examples."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows
from scripts.compile_swe_verification_training import check_memory
from scripts.run_swe_alert_memory_7b import decode_result


def evaluate(pairs, rows, component):
    references = {row["job_id"]: row for row in rows}
    if len(pairs) != len(references) or {pair["job_id"] for pair in pairs} != references.keys():
        raise ValueError("Base/adapter pairs do not cover the compiled development split")
    counts = {mode: Counter() for mode in ("base", "adapter")}
    cases = []
    for pair in pairs:
        row = references[pair["job_id"]]
        target = json.loads(row["completion"][0]["content"])
        if json.loads(pair["reference"]) != target:
            raise ValueError(f"Training reference changed: {row['job_id']}")
        data = json.loads(row["prompt"][1]["content"])
        review = dict(id=row["job_id"], target=target)
        for mode in counts:
            content = pair[mode]["text"]
            if component == "verifier":
                counts[mode]["required_alarms"] += target["decision"] == "ALERT"
            else:
                counts[mode]["expected_update_keys"] += len(target["entries"])
            try:
                if component == "verifier":
                    output = decode_result(content, set(data["visible_step_ids"]), False,
                                           allow_unjudgeable=True)
                    counts[mode]["decision_match"] += output["decision"] == target["decision"]
                    counts[mode]["alarm_hits"] += target["decision"] == output["decision"] == "ALERT"
                    counts[mode]["reference_source_overlap"] += bool(
                        set(output["evidence_steps"]).intersection(target["evidence_steps"]))
                else:
                    output = json.loads(content)
                    window = data["new_steps"]
                    check_memory(data["previous_memory"], output["entries"],
                                 window[0]["step_id"] - 1, window[-1]["step_id"])
                    def signatures(entries):
                        return {(item["key"], item["kind"], item["operation"]) for item in entries}
                    expected, observed = signatures(target["entries"]), signatures(output["entries"])
                    counts[mode]["matching_update_keys"] += len(expected & observed)
                    counts[mode]["predicted_update_keys"] += len(observed)
                counts[mode]["valid"] += 1
                review[mode] = output
            except (TypeError, KeyError, ValueError) as error:
                counts[mode]["invalid"] += 1
                review[mode] = dict(error=str(error), raw=content)
        cases.append(review)
    return dict(examples=len(pairs), component=component, counts=counts, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.data / "protocol.json").read_text(encoding="utf-8"))
    pairs = json.loads(args.paired.read_text(encoding="utf-8"))
    result = evaluate(pairs, read_rows(args.data / "dev.jsonl"), protocol["component"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(result["counts"])


if __name__ == "__main__":
    main()
