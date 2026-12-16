"""Minimal source normalization and stratified retrieval for verification annotation."""
from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata


def issue_key(instruction):
    match = re.search(r"<pr_description>(.*?)</pr_description>", instruction, re.S)
    if not match:
        raise ValueError("Missing issue description")
    issue = " ".join(unicodedata.normalize("NFKC", match.group(1)).split())
    return hashlib.sha256(issue.encode("utf-8")).hexdigest()


def normalize(messages):
    steps, issues, pending, observed = [], [], {}, set()
    for position, message in enumerate(messages):
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                key = call.get("id")
                function = call.get("function") or {}
                if not key or key in pending:
                    issues.append(dict(kind="invalid_or_duplicate_call_id", message=position))
                    continue
                observed.discard(key)
                raw = function.get("arguments")
                try:
                    args = json.loads(raw or "{}")
                except ValueError:
                    args = None
                kind = "terminal_control" if function.get("name") == "finish" else "tool_action"
                step = dict(step_id=len(steps) + 1, call_message=position, call_id=key,
                            thought=message.get("content") or None, tool=function.get("name"),
                            arguments=args, arguments_raw=raw, observation=None,
                            observation_message=None, record_kind=kind)
                steps.append(step)
                if kind == "tool_action":
                    pending[key] = step
        elif message["role"] == "tool":
            key = message.get("tool_call_id")
            if key in observed or key not in pending:
                kind = "duplicate_observation" if key in observed else "orphan_observation"
                issues.append(dict(kind=kind, message=position))
                continue
            observed.add(key)
            pending.pop(key).update(observation=message.get("content"), observation_message=position)
    issues.extend(dict(kind="pending_call", call_id=key) for key in pending)
    return steps, issues


def choose(index, excluded, limit, repo_cap):
    groups = defaultdict(list)
    for run in index:
        if run["source"] == "swe_gym" and run["task_id"] not in excluded:
            groups[run["task_id"]].append(run)
    pools = {"observed_success_floor": [], "unresolved_only_discovery": []}
    for runs in groups.values():
        eligible = [row for row in runs if not row["pairing_issues"] and not any(
            row["report"].get(key) for key in
            ("empty_generation", "error_eval", "test_timeout", "failed_apply_patch"))]
        successes = [row for row in runs if row["resolved"]]
        clean = [row for row in eligible if row["resolved"]]
        if clean and min(row["tool_calls"] for row in successes) >= 30:
            run = min(clean, key=lambda row: (row["tool_calls"], row["run_id"]))
            pools["observed_success_floor"].append((run, min(row["tool_calls"] for row in successes)))
        elif not successes:
            failures = [row for row in eligible if row["tool_calls"] >= 40]
            if failures:
                pools["unresolved_only_discovery"].append((
                    max(failures, key=lambda row: (row["tool_calls"], row["run_id"])), None))
    for pool in pools.values():
        pool.sort(key=lambda item: (-(item[1] or item[0]["tool_calls"]), item[0]["task_id"]))
    counts = Counter()
    chosen = []
    while len(chosen) < limit:
        previous = len(chosen)
        for stratum, pool in pools.items():
            while pool and counts[pool[0][0]["repo"]] >= repo_cap:
                pool.pop(0)
            if pool:
                run, _ = pool.pop(0)
                counts[run["repo"]] += 1
                chosen.append(dict(stratum=stratum, run=run))
            if len(chosen) == limit:
                break
        if len(chosen) == previous:
            break
    return chosen
