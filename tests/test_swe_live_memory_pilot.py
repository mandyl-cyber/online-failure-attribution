import json
from pathlib import Path
from threading import Event
import unittest

from tokenizers import Tokenizer

from scripts.run_swe_live_memory_pilot import ARMS, SELECTIVE, Shadow
from scripts.run_swe_prompt_memory import update
from segmenter.schema import Step


class LiveMemoryPilotTests(unittest.TestCase):
    def test_selective_skips_read_and_repeated_check_windows(self):
        tokenizer = Tokenizer.from_file("vendor/encoder_models/modernbert/tokenizer.json")
        rows = []

        def complete(messages, limit):
            if limit == 640:
                return '{"entries":[]}', {}
            return '{"decision":"PASS","evidence_steps":[],"issue_step":null}', {}

        shadow = Shadow(tokenizer, complete, rows.append, step_limit=1, arms=(SELECTIVE,))
        try:
            shadow.feed(Step(1, tool="read", observation="source"), "Repair")
            shadow.feed(Step(2, tool="run", action="pytest", observation="failed"), "Repair")
            shadow.feed(Step(3, tool="run", action="pytest", observation="failed"), "Repair")
        finally:
            shadow.close()
        self.assertEqual([r["step"] for r in rows if r["kind"] == "structure_skipped"], [1, 3])
        self.assertEqual([r["step"] for r in rows if r["kind"] == "publication"], [2])
    def test_missing_key_repairs_new_fact_without_relaxing_citations(self):
        tokenizer = Tokenizer.from_file("vendor/encoder_models/modernbert/tokenizer.json")
        fact = dict(kind="observed_check", scope="parser", observation="Observed an error.", source_steps=[1])
        encode = lambda row: json.dumps({"entries": [row]})
        first, kept, _ = update([], encode(fact), 0, 1, tokenizer, 512)
        second, _, _ = update(kept, encode(dict(fact, source_steps=[2])), 1, 2, tokenizer, 512)
        self.assertEqual(first[0]["key"], second[0]["key"])
        self.assertEqual(second[0]["operation"], "supersede")
        with self.assertRaises(ValueError):
            update([], encode(dict(fact, source_steps=[2])), 0, 1, tokenizer, 512)

    def test_structure_retry_publishes_and_later_check_reads_memory(self):
        tokenizer = Tokenizer.from_file("vendor/encoder_models/modernbert/tokenizer.json")
        rows = []

        def complete(messages, limit):
            user = json.loads(messages[1]["content"])
            if "new_steps" not in user:
                return '{"decision":"PASS","evidence_steps":[],"issue_step":null}', {}
            if messages[0]["content"].startswith("Summarize"):
                return '{"summary":"Check was observed.","source_steps":[1]}', {}
            repaired = "format_correction" in user
            return json.dumps({"entries": [{
                "key": "test", "operation": "append" if repaired else "supersede",
                "kind": "observed_check", "scope": "target", "observation": "Check was observed.",
                "source_steps": [1],
            }]}), {}

        shadow = Shadow(tokenizer, complete, rows.append, step_limit=1)
        try:
            shadow.feed(Step(1, tool="run", action="pytest", observation="passed"), "Repair")
            shadow.jobs.join()
            shadow.feed(Step(2, tool="finish"), "Repair")
        finally:
            shadow.close()
        invalid = next(row for row in rows if row["kind"] == "structure_invalid")
        self.assertIn("expected append", invalid["error"])
        self.assertIn("supersede", invalid["raw_response"])
        decisions = {row["arm"]: row for row in rows if row["kind"] == "decision" and row["step"] == 2}
        for arm in ARMS[1:]:
            self.assertEqual(decisions[arm]["memory_version"], 1)
            self.assertEqual(decisions[arm]["memory_sources"], 1)
            self.assertEqual(decisions[arm]["status"], "ok")

    def test_check_freezes_memory_while_structurer_is_in_flight(self):
        tokenizer = Tokenizer.from_file(str(Path("vendor/encoder_models/modernbert/tokenizer.json")))
        started, release = Event(), Event()
        receipts = []

        def complete(messages, limit):
            data = json.loads(messages[1]["content"])
            if "new_steps" not in data:
                return '{"decision":"TOLERATE","evidence_steps":[],"issue_step":null}', {}
            if messages[0]["content"].startswith("Summarize"):
                started.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release summarizer")
                return '{"summary":"A check failed.","source_steps":[1]}', {}
            return '{"entries":[]}', {}

        shadow = Shadow(tokenizer, complete, receipts.append, step_limit=1)
        try:
            shadow.feed(Step(1, tool="run", action="pytest", observation="failed"), "Repair")
            self.assertTrue(started.wait(5))
            shadow.feed(Step(2, tool="finish"), "Repair")
        finally:
            release.set()
            shadow.close()
        decisions = [row for row in receipts if row["kind"] == "decision" and row["step"] == 2]
        self.assertEqual({row["arm"] for row in decisions}, set(ARMS))
        self.assertTrue(all(row["memory_version"] is None and row["status"] == "ok" for row in decisions))
        self.assertTrue(any(row["kind"] == "publication" and row["step"] == 1 for row in receipts))
