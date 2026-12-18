"""Prepare outcome-blind finish review packets from the returned replays."""
import argparse
from pathlib import Path

from scripts.build_swe_verification_blind import read_rows, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = sorted({row["case"] for row in read_rows(args.batch / "predictions.jsonl")})
    packets = []
    template = []
    for case in cases:
        rows = read_rows(args.batch / case / "selective.jsonl")
        finish, = (row for row in rows if row["kind"] == "checkpoint" and row["terminal"])
        cutoff = finish["step"]
        observed = [row for row in rows if row["kind"] == "observed_step" and row["step"] <= cutoff]
        if [row["step"] for row in observed] != list(range(1, cutoff + 1)):
            raise ValueError(f"Incomplete observed prefix for {case}")
        packets.append(dict(case=case, cutoff=cutoff, task=observed[-1]["task"],
                            steps=[dict(step=row["step"], **{
                                key: row["record"][key]
                                for key in ("tool", "action", "observation", "thought", "exit_code")
                            }) for row in observed]))
        template.append(dict(case=case, reviewed=False, requirements=[], evidence_steps=[],
                             decision=None, issue_step=None, reason=""))
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "blind_prefixes.jsonl", packets)
    write_rows(args.out / "review_template.jsonl", template)
    print(f"Prepared {len(packets)} finish prefixes")


if __name__ == "__main__":
    main()
