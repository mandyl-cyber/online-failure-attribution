import json
import unittest

from scripts.rescore_phase1_display_quotes import displayed_records
from segmenter.phase1_memory_study import parse_answer


class DisplayQuoteTests(unittest.TestCase):
    def test_actual_field_label_quote_is_accepted_without_relaxing_literal_match(self):
        memory='MEMORY_UNIT_1\n[STEP_009] A test ran. Recorded action: pytest -q. Tool output: 10 passed.'
        original=dict(evidence_records={'STEP_009':'A test ran.\npytest -q\n10 passed'})
        answer=json.dumps(dict(answer='SUPPORTED',evidence=[dict(step_id='STEP_009',quote='Recorded action: pytest -q')],alarm='NO_SUPPORTED_CONCERN',reason='Observed command.'))
        with self.assertRaises(ValueError):parse_answer(answer,original)
        fixed=dict(evidence_records=displayed_records(memory))
        self.assertEqual(parse_answer(answer,fixed)['answer'],'SUPPORTED')

    def test_other_record_goal_container_and_index_are_excluded(self):
        memory=('MEMORY_UNIT_1\n[STEP_001]\nObservation one.\nMEMORY_UNIT_2\n[GOAL_002] tentative goal.\n'
                '[STEP_009]\nObservation nine.\nOBJECT INDEX\n{"object":["STEP_001","STEP_009"]}')
        r=displayed_records(memory)
        self.assertEqual(set(r),{'STEP_001','STEP_009'})
        self.assertNotIn('MEMORY_UNIT',r['STEP_001'])
        self.assertNotIn('tentative goal',r['STEP_001'])
        self.assertNotIn('Observation nine',r['STEP_001'])
        self.assertNotIn('OBJECT INDEX',r['STEP_009'])

    def test_fabricated_quote_still_fails(self):
        q=dict(evidence_records=displayed_records('[STEP_009]\n10 passed in 0.12s'))
        raw=json.dumps(dict(answer='SUPPORTED',evidence=[dict(step_id='STEP_009',quote='100 passed in 1 second')],alarm='NO_SUPPORTED_CONCERN',reason='Claim.'))
        with self.assertRaises(ValueError):parse_answer(raw,q)


if __name__=='__main__':unittest.main()
