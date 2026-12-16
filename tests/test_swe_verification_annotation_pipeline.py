import unittest

from scripts.compile_swe_verification_training import check_memory, memory_rows
from scripts.run_swe_verification_continuous import score_windows
from scripts.swe_verification_annotation_pipeline import validate


class SweVerificationAnnotationTests(unittest.TestCase):
    def test_draft_is_not_training_reference(self):
        packets = {"A:1": {"steps": [{"step_id": 1}]}}
        row = dict(id="A:1", verification_state="FAILED", decision="TOLERATE", evidence_steps=[1],
                   requirement="Keep behavior", observation="A test failed",
                   mechanism="initial_reproduction", review_status="ai_draft", check_step=1,
                   last_relevant_change_step=None, check_scope="required", observed_result="fail",
                   applicability="current")
        with self.assertRaises(ValueError):
            validate(packets, [row], {"adjudicated"})
        with self.assertRaises(ValueError):
            validate(packets, [dict(row, evidence_steps=[2])], {"ai_draft"})

    def test_trigger_miss_and_invalid_run_are_distinct(self):
        ref = dict(id="event1", task="A", first_alert_interval=[2, 3], last_active_step=4,
                   review_status="adjudicated")
        request = dict(id="A:2", arm="recent_raw")
        report = score_windows([request], [], [ref], [])
        self.assertEqual(report["recent_raw"]["windows"][0]["status"], "incomplete")
        self.assertEqual(report["automatic_evidence"]["windows"][0]["status"], "miss")

    def test_structurer_can_cite_prior_memory_but_needs_new_evidence(self):
        old = [dict(key="test", source_steps=[1])]
        entry = dict(key="test", operation="supersede", kind="observed_check", scope="test",
                     observation="Rerun passed", source_steps=[1, 2])
        check_memory(old, [entry], 1, 2)
        with self.assertRaises(ValueError):
            check_memory(old, [dict(entry, source_steps=[1])], 1, 2)
        with self.assertRaises(ValueError):
            check_memory(old, [dict(entry, source_steps=[2, 3])], 1, 2)

    def test_empty_increment_is_trainable(self):
        packet = dict(task="Check behavior", previous_cutoff=0, window_steps=[dict(step_id=1, text="[1] read")])
        label = dict(id="A:1", review_status="adjudicated", previous_cutoff=0, previous_memory=[], entries=[])
        rows = list(memory_rows({"A:1": packet}, [label]))
        self.assertEqual(rows[0]["completion"][0]["content"], '{"entries": []}')
