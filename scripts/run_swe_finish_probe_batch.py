"""Run selective replay and four finish probes for every frozen candidate."""
import argparse
from pathlib import Path
import subprocess
import sys

from scripts.build_swe_verification_blind import read_rows, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--delay", type=float, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = []
    for row in read_rows(args.cohort):
        case, packet = row["case"], Path(row["packet"])
        folder = args.out / case
        log = folder / "selective.jsonl"
        if not log.exists():
            subprocess.run([sys.executable, "-u", "-m", "scripts.run_swe_live_memory_pilot",
                            str(packet / "steps.jsonl"), "--normalized-task", str(packet / "task.json"),
                            "--tokenizer", str(args.tokenizer), "--arm", "selective_memory",
                            "--replay-step-delay", str(args.delay), "--out", str(log)], check=True)
        if not any(event["kind"] == "session_end" and event["terminal"] for event in read_rows(log)):
            raise ValueError(f"Incomplete selective replay: {log}")
        predictions = folder / "probe" / "predictions.jsonl"
        if not predictions.exists() or len(read_rows(predictions)) != 4:
            subprocess.run([sys.executable, "-m", "scripts.probe_swe_check_receipts",
                            "--log", str(log), "--tokenizer", str(args.tokenizer),
                            "--out", str(folder / "probe"), "--four-arm-case", case], check=True)
        result.extend(read_rows(predictions))
        write_rows(args.out / "predictions.jsonl", result)


if __name__ == "__main__":
    main()
