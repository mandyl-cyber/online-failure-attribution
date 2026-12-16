"""Render audited finish evidence as prose and as fields with identical facts."""
import argparse
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows

PILOT = Path("pilot/swe_completion_field_audit_v1")
SOURCE = Path("pilot/swe_completion_evidence_state_v1/requests.jsonl")


def build(facts, requests):
    reviewed = {row["id"]: row for row in requests if row["arm"] == "reviewed_evidence"}
    for fact in facts:
        key = fact["id"]
        original = reviewed[key]
        finish = int(key.rsplit(":", 1)[1])
        sources = fact["source_steps"]
        if any(type(step) is not int or not 1 <= step < finish for step in sources):
            raise ValueError(f"Evidence beyond pre-finish steps: {key}")
        values = (
            ("Required behavior", fact["requirement"]),
            ("Observed check", fact["observed_check"]),
            ("Relevant change", fact["last_change"]),
        )
        header = f"Source steps: {sources}\n"
        prose = " ".join(value for _, value in values)
        fields = "\n".join(f"{label}: {value}" for label, value in values)
        yield original
        for arm, text in (("audited_prose", prose), ("audited_fields", fields)):
            request = dict(original, arm=arm, completion_coverage=header + text,
                           visible_step_ids=sources)
            request.pop("evidence_tokens", None)
            yield request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    requests = list(build(read_rows(PILOT / "facts.jsonl"), read_rows(SOURCE)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(args.out, requests)
    print(f"{len(requests)} field-audit replay requests")


if __name__ == "__main__":
    main()
