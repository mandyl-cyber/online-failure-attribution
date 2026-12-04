import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from segmenter.phase1_memory_study import unit_text,choose_records,parse_answer,ARMS,CORE_ARMS,report,raw_history
from segmenter.verifier_calibration import save,write_lines,lines


class Tokenizer:
    def encode(self,text,add_special_tokens=False):return list(text)
    def decode(self,tokens):return ''.join(tokens)


def record(i,kind='observed_output'):
    return dict(id=f'STEP_{i:03d}',step=i,kind=kind,summary=f'The test at {i} reported ten passes.',
                action='pytest -q tests/test_config.py',observation='10 passed in 0.12s',objects=['/app/config.py'],
                fixed=(i-1)//8,functional=i//3,subgoal=i//12,available_at_step=i)


class Phase1Tests(unittest.TestCase):
    def test_grouping_changes_only_containers_and_retains_content(self):
        rr=[record(1),record(9)]
        for arm in CORE_ARMS:
            text=unit_text(rr,arm,[])
            for r in rr:
                self.assertIn(r['summary'],text)
                self.assertIn(r['action'],text)
                self.assertIn(r['observation'],text)
        self.assertNotEqual(unit_text(rr,'fixed_summary',[]),unit_text(rr,'subgoal_summary',[]))

    def test_only_association_arm_receives_typed_edges(self):
        edge=dict(**{'from':'STEP_001','to':'STEP_009'},relation='checks_same_scope',cross_unit=True,available_at_step=9)
        rr=[record(1),record(9)]
        self.assertNotIn('checks_same_scope',unit_text(rr,'fixed_structured', [edge]))
        self.assertIn('checks_same_scope',unit_text(rr,'fixed_structured_dependencies',[edge]))
        self.assertNotIn('STEP_010',unit_text(rr,'fixed_structured_dependencies',[dict(edge,to='STEP_010')]))

    def test_common_budget_selection_is_query_independent(self):
        selected=choose_records(Tokenizer(),[record(i) for i in range(1,12)],[],2200)
        self.assertTrue(selected)
        self.assertTrue(all(len(unit_text(selected,a,[]))<=2200 for a in ARMS))

    def test_negatives_must_also_quote_visible_evidence(self):
        q=dict(evidence_records={'STEP_009':'10 passed in 0.12s'})
        a=dict(answer='NOT_ESTABLISHED',evidence=[],alarm='NO_SUPPORTED_CONCERN',reason='An edit is not validation.')
        with self.assertRaisesRegex(ValueError,'cite evidence'):parse_answer(json.dumps(a),q)
        a['evidence']=[dict(step_id='STEP_009',quote='10 passed in 0.12s')]
        self.assertEqual(parse_answer(json.dumps(a),q)['answer'],'NOT_ESTABLISHED')

    def test_future_id_goal_id_and_fabricated_quote_are_rejected(self):
        q=dict(evidence_records={'STEP_009':'10 passed in 0.12s'})
        base=dict(answer='SUPPORTED',evidence=[dict(step_id='STEP_009',quote='10 passed in 0.12s')],alarm='NO_SUPPORTED_CONCERN',reason='Observed result.')
        for step,quote in [('STEP_010','10 passed in 0.12s'),('GOAL_009','10 passed in 0.12s'),('STEP_009','100 passed in 1s')]:
            a=copy.deepcopy(base);a['evidence']=[dict(step_id=step,quote=quote)]
            with self.assertRaises(ValueError):parse_answer(json.dumps(a),q)

    def test_unknown_is_allowed_but_not_a_determinate_answer(self):
        q=dict(evidence_records={})
        a=dict(answer='UNKNOWN',evidence=[],alarm='INSUFFICIENT_INPUT',reason='Required historical record is not retained.')
        self.assertEqual(parse_answer(json.dumps(a),q)['answer'],'UNKNOWN')

    def test_scoring_keeps_unknown_failed_missing_and_wrong_evidence_in_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'pack';out=Path(directory)/'out'
            save(root/'protocol.json',dict(requests_per_model=len(ARMS)))
            queries=[dict(key='P:'+arm,probe_id='P',trace_id='T01',arm=arm,probe_type='event_grounding',prompt_sha256='same') for arm in ARMS]
            write_lines(root/'requests.jsonl',queries)
            write_lines(root/'references.jsonl',[dict(probe_id='P',trace_id='T01',answer='SUPPORTED',required_steps=['STEP_009'])])
            def answer(label,step):return dict(answer=label,evidence=[dict(step_id=step,quote='10 passed in 0.12s')] if step else [],alarm='NO_SUPPORTED_CONCERN')
            rows=[dict(key=queries[0]['key'],prompt_sha256='same',status='valid',answer=answer('SUPPORTED','STEP_009')),
                  dict(key=queries[1]['key'],prompt_sha256='same',status='valid',answer=answer('UNKNOWN',None)),
                  dict(key=queries[2]['key'],prompt_sha256='same',status='failed'),
                  dict(key=queries[3]['key'],prompt_sha256='same',status='valid',answer=answer('SUPPORTED','STEP_008'))]
            write_lines(out/'qwen7b/results.jsonl',rows)
            with patch('segmenter.phase1_memory_study.validate'):
                result=report(root,out)
            groups=result['models']['qwen7b']['arms']
            self.assertEqual(groups[ARMS[0]]['grounded_exact'],1)
            self.assertEqual(groups[ARMS[1]]['grounded_exact'],0)
            self.assertEqual(groups[ARMS[2]]['failed'],1)
            self.assertEqual(groups[ARMS[3]]['exact_label'],1)
            self.assertEqual(groups[ARMS[3]]['grounded_exact'],0)
            self.assertEqual(groups[ARMS[4]]['missing'],1)

    def test_raw_baseline_counts_its_header_in_budget_and_excludes_future_records(self):
        body,records=raw_history(Tokenizer(),[dict(step_id=9,action='cat config.py',observation='x'*5000+' actual result')],500)
        self.assertLessEqual(len(body),500)
        self.assertEqual(set(records),{'STEP_009'})
        self.assertNotIn('STEP_009',records['STEP_009'])


if __name__=='__main__':unittest.main()
