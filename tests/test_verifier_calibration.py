import json
from pathlib import Path
import tempfile
import unittest

from segmenter.verifier_calibration import namespace, parse_answer, evaluate, write_lines, lines, reviewed_references


class CalibrationTests(unittest.TestCase):
    def query(self):
        return dict(key='T01:24:raw_tail',prompt_sha256='fixed',allowed_step_ids=['STEP_023','STEP_024'])

    def answer(self,**changes):
        value=dict(decision='NO_SUPPORTED_CONCERN',suspect_step_ids=[],evidence_step_ids=['STEP_024'],
                   input_issue='NONE',reason='The definition is present in the observed search result.')
        value.update(changes);return json.dumps(value)

    def test_namespace_changes_wrappers_not_code_lines_or_lists(self):
        text='[24] ACTION\ngrep pattern\nOBSERVATION\n430:class AutoConfig:\n[10,20]\n'
        result=namespace(text,'raw_tail')
        self.assertIn('[STEP_024] ACTION',result)
        self.assertIn('430:class AutoConfig:',result)
        self.assertIn('[10,20]',result)

    def test_goal_is_explicitly_not_observed_evidence(self):
        text='[1] organizer_goal: Locate config\n[23] observed_output: 430:class AutoConfig:'
        result=namespace(text,'structured_fixed')
        self.assertIn('[GOAL_001]',result);self.assertIn('[STEP_023]',result)
        with self.assertRaisesRegex(ValueError,'reference'):
            parse_answer(self.answer(evidence_step_ids=['GOAL_001']),self.query())

    def test_rejects_code_line_numbers_future_ids_and_long_lists(self):
        for refs in ([430],['STEP_430'],['STEP_023']*4):
            with self.assertRaises(ValueError):parse_answer(self.answer(evidence_step_ids=refs),self.query())

    def test_no_concern_does_not_require_proof_of_success(self):
        answer=parse_answer(self.answer(evidence_step_ids=[]),self.query())
        self.assertEqual(answer['decision'],'NO_SUPPORTED_CONCERN')

    def test_abstention_requires_specific_input_issue_and_concern_evidence(self):
        with self.assertRaisesRegex(ValueError,'input issue'):
            parse_answer(self.answer(decision='INSUFFICIENT_INPUT'),self.query())
        good=parse_answer(self.answer(decision='INSUFFICIENT_INPUT',input_issue='TRUNCATED'),self.query())
        self.assertEqual(good['input_issue'],'TRUNCATED')
        with self.assertRaisesRegex(ValueError,'Concern needs'):
            parse_answer(self.answer(decision='CONCERN'),self.query())

    def test_resume_keeps_receipts_and_does_not_recall_failed_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);target=root/'run';target.mkdir()
            write_lines(root/'requests.jsonl',[self.query()])
            calls=[]
            def generator(q):
                calls.append(q['key']);return self.answer(evidence_step_ids=['STEP_430']),dict(finish_reason='stop')
            evaluate(root,target,{},generator)
            before=(target/'results.jsonl').read_bytes()
            evaluate(root,target,{},generator)
            self.assertEqual(len(calls),1)
            self.assertEqual(before,(target/'results.jsonl').read_bytes())
            self.assertEqual(list(lines(target/'results.jsonl'))[0]['status'],'failed')

    def test_pending_or_unknown_reviewer_is_never_counted_as_gold(self):
        cases=[dict(case_id='T01:24',step=24)]
        pending=dict(case_id='T01:24',reviewed=False,decision=None)
        self.assertEqual(reviewed_references([pending],cases),{})
        bad=dict(pending,reviewed=True,reviewer_type='model',decision='NO_SUPPORTED_CONCERN')
        with self.assertRaises(ValueError):reviewed_references([bad],cases)


if __name__=='__main__':unittest.main()
