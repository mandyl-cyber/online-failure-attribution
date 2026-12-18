"""Run the visible-reference contrast against frozen finish requests."""
import argparse
from pathlib import Path
import subprocess
import sys

from scripts.build_swe_verification_blind import read_rows, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    originals = [row for row in read_rows(args.batch / "predictions.jsonl")
                 if row["arm"] == "finish_strict_json"]
    cases = sorted({row["case"] for row in originals})
    if not cases or len(cases) != len(originals):
        parser.error("Expected one original strict prediction per case")
    if args.batch.resolve() == args.out.resolve():
        parser.error("Output must differ from the original batch directory")
    results = []
    for case in cases:
        request = args.batch / case / "probe" / "requests.jsonl"
        destination = args.out / case
        command = [sys.executable, "-m", "scripts.probe_swe_check_receipts",
                   "--frozen-requests", str(request), "--out", str(destination),
                   "--model", args.model, "--port", str(args.port)]
        if args.prepare_only:
            command.append("--prepare-only")
        subprocess.run(command, check=True)
        if not args.prepare_only:
            prediction, = read_rows(destination / "predictions.jsonl")
            if prediction["case"] != case:
                raise ValueError(f"Unexpected case ID in {destination}")
            results.append(prediction)
            write_rows(args.out / "predictions.jsonl", results)
    print(f"{'Prepared' if args.prepare_only else 'Evaluated'} {len(cases)} frozen cases")


if __name__ == "__main__":
    main()
