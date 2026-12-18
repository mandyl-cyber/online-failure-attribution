"""Compare strict and optional-location decoding without new model calls."""
import argparse
from collections import Counter
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.run_swe_alert_memory_7b import decode_result


def audit(batch, arm, nested):
    for row in read_rows(batch / "predictions.jsonl"):
        if row["arm"] != arm:
            continue
        case_dir = batch / row["case"]
        request_dir = case_dir / "probe" if nested else case_dir
        request, = [item for item in read_rows(request_dir / "requests.jsonl")
                    if item["arm"] == arm and item["case"] == row["case"]]
        visible = set(request["data"]["visible_step_ids"])
        try:
            result = decode_result(row["raw_response"], visible, False, allow_unjudgeable=True,
                                   allow_unlocalized_alert=True)
        except ValueError as error:
            result = dict(error=str(error))
        yield dict(case=row["case"], arm=arm, before=row.get("decision", row.get("error")),
                   after=result.get("decision", result.get("error")), result=result,
                   raw_response=row["raw_response"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strict_batch", type=Path)
    parser.add_argument("reference_batch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    strict = list(audit(args.strict_batch, "finish_strict_json", True))
    reference = list(audit(args.reference_batch, "finish_visible_references", False))
    cases = [{row["case"] for row in rows} for rows in (strict, reference)]
    if not cases[0] or cases[0] != cases[1] or any(
        len(rows) != len(cases[0]) for rows in (strict, reference)
    ):
        parser.error("Expected one response per arm for the same cases")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, strict + reference)
    for rows in (strict, reference):
        print(rows[0]["arm"], dict(Counter((row["before"], row["after"]) for row in rows)))


if __name__ == "__main__":
    main()
