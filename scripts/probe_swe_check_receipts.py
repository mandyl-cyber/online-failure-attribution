"""Compare a frozen finish snapshot with and without verbatim check receipts."""
import argparse
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

from scripts.build_swe_verification_blind import read_rows, write_rows
from scripts.prepare_swe_verification_replay import clip_step, history_for, tokens
from scripts.run_swe_alert_memory_7b import decode_result
from scripts.run_swe_live_memory_pilot import CHECK, SELECTIVE, VERIFIER


FINISH_PROMPT = (
    " At a real finish, compare the actual check output against each material task requirement. "
    "Return ALERT if a relevant current check shows an unmet requirement and there is no visible "
    "correction, even if the command exited zero. Return PASS when the relevant result supports "
    "completion on the current code. Use UNJUDGEABLE if the check scope or applicability is unclear. "
    "Cite the observed result and any later relevant change."
)
STRICT_OUTPUT = (
    " Output exactly one JSON object and stop. Do not add Markdown or explanation. "
    "For ALERT, evidence_steps must include the observed check result that supports the gap "
    "when one is present. A finish step may be cited in addition to the check result."
)
VISIBLE_REFERENCES = (
    " Use only integer IDs from the visible_step_ids list for evidence_steps and issue_step. "
    "Numbers in commands, file paths, test names, and tool output are not step IDs. "
    "Set issue_step to null unless the decision is ALERT and a visible step supports the location. "
    "For an ALERT with clear evidence but no supported location, keep the ALERT and use null. "
    "Use an empty evidence_steps list when no visible step supports the decision."
)
PROBE_REFERENCES = {"A026": ("ALERT", 32), "config_overrides": ("PASS", 14)}


def build(rows, tokenizer, receipt_budget=300, history_budget=1000, source_arm=SELECTIVE):
    finish, = [row for row in rows if row["kind"] == "checkpoint" and row["terminal"]]
    cutoff = finish["step"]
    decision, = [row for row in rows if row["kind"] == "decision" and row["arm"] == source_arm
                 and row["step"] == cutoff]
    version = decision["memory_version"]
    published = [row for row in rows if row["kind"] == "publication" and row["arm"] == source_arm
                 and row["step"] == version and row["at"] <= finish["at"]]
    if version is not None and len(published) != 1:
        raise ValueError("Cannot reconstruct the memory snapshot visible at finish")
    text = published[0]["memory"] if published else ""
    refs = set(published[0]["source_steps"]) if published else set()
    source = [row for row in rows if row["kind"] == "observed_step" and row["step"] <= cutoff]
    current = source[-1]
    if current["step"] != cutoff:
        raise ValueError("Terminal step record is missing")

    def render(row):
        step = row["record"]
        return clip_step(tokenizer, f"[{row['step']}] {step['tool']}\n{step['action']}\n"
                         f"Observation: {step['observation']}\nAgent thought: {step['thought']}", 640)

    checks = {}
    for row in source[:-1]:
        step = row["record"]
        command = step["action"]
        if step["tool"] == "run" and step["observation"] and (
                step["attrs"].get("verify_kind") or CHECK.match(command.strip())):
            checks[command] = row
    excerpts = []
    for row in sorted(checks.values(), key=lambda row: row["step"]):
        step = row["record"]
        output = step["observation"].split("[Python Interpreter:", 1)[0]
        excerpts.append(f"[{row['step']}] {step['action']}\n"
                        f"Exit code: {step['exit_code']}\nObserved output:\n{output}")
    receipt = history_for(tokenizer, excerpts, receipt_budget)
    if not receipt:
        raise ValueError("No check receipts fit the comparison budget")
    recent = [render(row) for row in source[:-1] if version is None or row["step"] > version]
    requests = []
    for arm, evidence in (("frozen_selective", ""), ("selective_with_receipts", receipt)):
        memory = text + ("\n\nDirect check receipts (scope and version may differ):\n" + evidence
                         if evidence else "")
        remaining = history_budget - len(tokens(tokenizer, memory + "\n"))
        if remaining < 0:
            raise ValueError("Memory plus receipts exceed the history budget")
        raw = history_for(tokenizer, recent, remaining)
        now = render(current)
        visible = refs | {int(n) for n in re.findall(r"(?m)^\[(\d+)\] ", evidence + "\n" + raw + "\n" + now)}
        if len(tokens(tokenizer, memory + "\n" + raw)) > history_budget:
            raise ValueError("Combined history exceeds budget")
        data = dict(task=current["task"], memory=memory, history=raw, current=now, terminal=True,
                    visible_step_ids=sorted(visible))
        requests.append(dict(arm=arm, step=cutoff, memory_version=version, data=data))
    return requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log", type=Path)
    source.add_argument("--frozen-requests", type=Path,
                        help="Reuse a four-arm request file and add a visible-reference arm")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen-local")
    parser.add_argument("--port", type=int, default=30001)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--positive-log", type=Path, help="Run a paired finish-prompt contrast with this control")
    parser.add_argument("--strict-output-arm", action="store_true")
    parser.add_argument("--four-arm-case", help="Run all four variants for one selective replay log")
    args = parser.parse_args()
    if args.frozen_requests:
        if args.four_arm_case or args.positive_log or args.strict_output_arm:
            parser.error("--frozen-requests is a separate experiment mode")
        rows = [row for row in read_rows(args.frozen_requests) if row["arm"] == "finish_strict_json"]
        if len(rows) != 1:
            parser.error("Expected one frozen finish_strict_json request")
        original = rows[0]
        requests = [dict(original, arm="finish_visible_references",
                         system=original["system"] + VISIBLE_REFERENCES)]
    else:
        if not args.tokenizer:
            parser.error("--log requires --tokenizer")
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        requests = build(read_rows(args.log), tokenizer)
    if args.four_arm_case:
        if args.positive_log or args.strict_output_arm:
            parser.error("--four-arm-case is a separate experiment mode")
        baseline, with_receipt = requests
        requests = [
            dict(row, case=args.four_arm_case, arm=arm, system=VERIFIER + suffix)
            for arm, row, suffix in (
                ("selective_baseline", baseline, ""),
                ("direct_receipts", with_receipt, ""),
                ("finish_prompt", with_receipt, FINISH_PROMPT),
                ("finish_strict_json", with_receipt, FINISH_PROMPT + STRICT_OUTPUT),
            )
        ]
    elif args.positive_log:
        negative = requests[1]
        positive = build(read_rows(args.positive_log), tokenizer, source_arm="recent_raw")[1]
        variants = [("general_prompt", ""), ("finish_prompt", FINISH_PROMPT)]
        if args.strict_output_arm:
            variants.append(("finish_strict_json", FINISH_PROMPT + STRICT_OUTPUT))
        requests = [
            dict(row, case=case, arm=arm, system=VERIFIER + suffix)
            for case, row in (("A026", negative), ("config_overrides", positive))
            for arm, suffix in variants
        ]
    elif args.strict_output_arm:
        parser.error("--strict-output-arm requires --positive-log")
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "requests.jsonl", requests)
    if args.prepare_only:
        return
    results = []
    for row in requests:
        data = row["data"]
        body = dict(model=args.model, temperature=0, max_tokens=192, messages=[
            dict(role="system", content=row.get("system", VERIFIER)),
            dict(role="user", content=json.dumps(data, ensure_ascii=False)),
        ])
        request = Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                          data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urlopen(request, timeout=180) as response:
            output = json.load(response)
        elapsed_ms = (time.perf_counter() - started) * 1000
        content = output["choices"][0]["message"]["content"]
        receipt = dict(arm=row["arm"], step=row["step"], elapsed_ms=elapsed_ms,
                       usage=output.get("usage"), raw_response=content)
        if "case" in row:
            receipt["case"] = row["case"]
        try:
            receipt.update(decode_result(content, set(data["visible_step_ids"]), False,
                                         allow_unjudgeable=True), status="ok")
        except ValueError as error:
            receipt.update(status="invalid", error=str(error))
        try:
            receipt["exact_json_object"] = isinstance(json.loads(content), dict)
        except (ValueError, TypeError):
            receipt["exact_json_object"] = False
        if row.get("case") in PROBE_REFERENCES:
            expected, source = PROBE_REFERENCES[row["case"]]
            receipt["reference_decision_match"] = receipt.get("decision") == expected
            receipt["reference_check_cited"] = source in receipt.get("evidence_steps", [])
        results.append(receipt)
        write_rows(args.out / "predictions.jsonl", results)
        print(row.get("case", ""), row["arm"], receipt.get("decision") or receipt.get("error"), flush=True)


if __name__ == "__main__":
    main()
