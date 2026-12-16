import unittest

from segmenter.verification_ledger import Check, Requirement, VerificationLedger


PATH = "/workspace/demo/source.py"
FIXTURE = "/workspace/demo/test_source.py"


def step(number, tool, command, observation, **arguments):
    return dict(step_id=number, tool=tool, arguments=dict(command=command, **arguments),
                observation=observation)


class VerificationLedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = VerificationLedger([
            Requirement("behavior", "Return the required result", (PATH, FIXTURE), (
                Check(r"python test_source\.py", "passed", ("required behavior passed",), 0),
                Check(r"python test_source\.py", "failed", ("AssertionError: wrong result",), 1),
            )),
        ])

    def run_check(self, number, output, code):
        self.ledger.feed(step(number, "execute_bash", "python test_source.py",
                              f"OBSERVATION:\n{output}\n[Command finished with exit code {code}]"))

    def edit(self, number, command, observation, path=PATH):
        self.ledger.feed(step(number, "str_replace_editor", command, f"OBSERVATION: {observation}", path=path))

    def test_failed_check_survives_views_and_failed_edits(self):
        self.run_check(1, "AssertionError: wrong result", 1)
        self.edit(2, "view", f"Contents of {PATH}")
        self.edit(3, "str_replace", f"ERROR: No replacement was performed in {PATH}.")
        result = self.ledger.snapshot()[0]
        self.assertEqual(result["verification_state"], "FAILED")
        self.assertEqual(result["check"].step, 1)

    def test_edit_invalidates_and_undo_restores_matching_receipt(self):
        self.run_check(1, "required behavior passed", 0)
        self.edit(2, "insert", f"The file {PATH} has been edited.")
        self.assertEqual(self.ledger.snapshot()[0]["verification_state"], "RECHECK_REQUIRED")
        self.run_check(3, "AssertionError: wrong result", 1)
        self.edit(4, "undo_edit", f"Last edit to {PATH} undone successfully.")
        result = self.ledger.snapshot()[0]
        self.assertEqual(result["verification_state"], "VERIFIED")
        self.assertEqual(result["check"].step, 1)
        self.assertEqual(result["last_observed_check"].step, 3)

    def test_fixture_changes_and_opaque_writes_invalidate(self):
        self.run_check(1, "required behavior passed", 0)
        self.edit(2, "insert", f"The file {FIXTURE} has been edited.", path=FIXTURE)
        self.assertEqual(self.ledger.snapshot()[0]["verification_state"], "RECHECK_REQUIRED")
        self.ledger.confirmed_change(FIXTURE, 3, opaque=True)
        self.edit(4, "undo_edit", f"Last edit to {FIXTURE} undone successfully.", path=FIXTURE)
        self.assertIsNone(self.ledger.snapshot()[0]["check"])

    def test_bare_zero_exit_and_failing_expected_exit_are_unresolved(self):
        self.run_check(1, "process completed", 0)
        self.run_check(2, "required behavior passed", 1)
        self.assertEqual(self.ledger.snapshot()[0]["verification_state"], "UNRESOLVED")
