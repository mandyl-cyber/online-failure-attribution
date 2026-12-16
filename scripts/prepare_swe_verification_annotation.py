"""Select task-disjoint SWE prefixes before any annotation or model inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.swe_verification_cohort_source import choose, issue_key, normalize

BASE = Path("out/long_swe_admission_v3")
SPLITS = {"pilot": 12, "train": 28, "development": 12, "locked_test": 20}
EXIT = re.compile(r"\[Command finished with exit code (-?\d+)\]")
CHECK = re.compile(
    r"^(?:cd [^\n]+? && )?(?:pytest\b|mypy\b|ruff check\b|tox\b|dvc repro\b|"
    r"python[\d.]*\s+(?:-m (?:pytest|unittest)\b|[^\s]*?(?:repro\w*|test_\w+)\.py\b))"
)


def exclusions():
    tasks, issues = set(), set()
    registries = [BASE / "selection.json", Path("out/long_swe_discovery_v1/selection.json"),
                  Path("pilot/long_swe_discovery_v1/combined_development_registry.json")]
    for path in registries:
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data if isinstance(data, list) else data["candidates"]:
            tasks.add(row.get("task_id") or row.get("run", {}).get("task_id"))
            issues.add(row.get("issue_group"))
    for path in [*Path("out").glob("swe_completion_fresh_pool_v*/inventory.jsonl"),
                 Path("pilot/swe_completion_independent_v1/inventory.jsonl"),
                 Path("out/swe_completion_independent_v1/inventory.jsonl"),
                 Path("out/swe_completion_protocol_v1/inventory.jsonl")]:
        tasks.update(row["task_id"] for row in read_rows(path))
    return tasks, issues


def prefix_points(steps):
    terminal = steps[-1]["step_id"] if steps[-1]["record_kind"] == "terminal_control" else None
    last = steps[-1]["step_id"]
    checks = []
    for row in steps:
        command = (row["arguments"] or {}).get("command", "")
        exits = EXIT.findall(row["observation"] or "")
        if isinstance(command, str) and CHECK.match(command.strip()) and len(exits) == 1:
            checks.append((row["step_id"], int(exits[0])))
    failure = next((step for step, code in checks if code != 0 and step <= last - 2), None)
    early = failure or max(1, last // 3)
    subsequent = [(step, code) for step, code in checks if early < step < last]
    recovered = next((step for step, code in subsequent if code == 0), None)
    late = recovered or (subsequent[-1][0] if subsequent else max(early + 1, 2 * last // 3))
    return [(early, "early_check" if failure is not None else "early_progress"),
            (late, "subsequent_check" if subsequent else "late_progress"),
            (last, "finish" if terminal is not None else "last_observed")]


def prepare(out, retain=None):
    import pyarrow.parquet as pq

    if (out / "selection.jsonl").exists():
        raise ValueError("Selection already frozen")
    index = read_rows(BASE / "admin" / "run_index.jsonl")
    excluded, seen_issues = exclusions()
    excluded.update(row["task_id"] for row in index if row["source"] == "codetrace")
    remaining = Counter(SPLITS)
    assigned = Counter()
    manifest, prefixes, removed = [], [], []
    highest = 0
    if retain:
        previous = read_rows(retain / "selection.jsonl")
        previous_prefixes = read_rows(retain / "prefix_index.jsonl")
        for row in previous:
            cid, split = row["id"], row["split"]
            highest = max(highest, int(cid[1:]))
            if row["task_id"] in excluded or row["issue_group"] in seen_issues:
                removed.append(row)
            else:
                packet = out / split / cid
                shutil.copytree(retain / split / cid, packet, dirs_exist_ok=True)
                manifest.append(row)
                prefixes.extend(point for point in previous_prefixes if point["task"] == cid)
                remaining[split] -= 1
                assigned[split, row["stratum"]] += 1
            excluded.add(row["task_id"])
            seen_issues.add(row["issue_group"])
    candidates = choose(index, excluded, limit=104, repo_cap=18)
    offsets = {(item["run"]["source_file"], item["run"]["row"]) for item in candidates}
    raw = {}
    for source in sorted({source for source, _ in offsets}):
        offset = 0
        for batch in pq.ParquetFile(source).iter_batches(batch_size=32, columns=["messages"]):
            for row in batch.to_pylist():
                if (source, offset) in offsets:
                    raw[source, offset] = row["messages"]
                offset += 1
    for candidate in candidates:
        if not any(remaining.values()):
            break
        run = candidate["run"]
        key = run["source_file"], run["row"]
        messages = raw[key]
        task = next(row["content"] for row in messages if row["role"] == "user")
        group = issue_key(task)
        if group in seen_issues:
            continue
        steps, issues = normalize(messages)
        if issues or len(steps) < 21:
            continue
        points = prefix_points(steps)
        if len({point for point, _ in points}) != 3:
            continue
        choices = [split for split in SPLITS if remaining[split]]
        stratum = candidate["stratum"]
        split = min(choices, key=lambda name: (assigned[name, stratum] / SPLITS[name],
                                               (SPLITS[name] - remaining[name]) / SPLITS[name],
                                               name != "pilot"))
        remaining[split] -= 1
        assigned[split, stratum] += 1
        seen_issues.add(group)
        highest += 1
        cid = f"A{highest:03d}"
        packet = out / split / cid
        packet.mkdir(parents=True, exist_ok=True)
        (packet / "task.json").write_text(json.dumps({"instruction": task}, ensure_ascii=False), encoding="utf-8")
        write_rows(packet / "steps.jsonl", steps)
        manifest.append(dict(id=cid, split=split, task_id=run["task_id"], issue_group=group,
                             repo=run["repo"], source=key[0], row=key[1], run_id=run["run_id"],
                             steps=len(steps), step_hash=sha256((packet / "steps.jsonl").read_bytes()).hexdigest(),
                             stratum=stratum))
        prefixes.extend(dict(id=f"{cid}:{point}", task=cid, split=split, cutoff=point, anchor=anchor)
                        for point, anchor in points)
    write_rows(out / "selection.jsonl", manifest)
    write_rows(out / "prefix_index.jsonl", prefixes)
    write_rows(out / "removed_prior_overlap.jsonl", removed)
    summary = dict(tasks=dict(Counter(row["split"] for row in manifest)),
                   prefixes=dict(Counter(row["split"] for row in prefixes)),
                   remaining=dict(remaining), repos=dict(Counter(row["repo"] for row in manifest)),
                   removed_prior_overlap=len(removed),
                   confirmed_necessary_action_long_tasks=0)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retain", type=Path, help="Keep unaffected tasks in a previously selected cohort")
    args = parser.parse_args()
    prepare(args.out, args.retain)
