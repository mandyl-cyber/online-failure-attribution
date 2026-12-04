from pathlib import Path
import json
import tempfile
import unittest

from segmenter.alert_annotation_pilot import save,write_lines,read,sha,digest
from segmenter.failure_alert_experiment import (ARMS,LABELS,LabelGrammar,action_excerpt,
    memory_views,metrics,score,implementation,load_results,validate,prompt_tokens)


class CharTokenizer:
    eos_token_id=0
    def encode(self,text,add_special_tokens=False):return [ord(c) for c in text]
    def decode(self,ids):return ''.join(chr(i) for i in ids)


class FailureAlertTests(unittest.TestCase):
    def test_prompt_counts_tokens_not_mapping_fields(self):
        class DictTokenizer:
            def apply_chat_template(self,*args,**kwargs):
                return dict(input_ids=list(range(100)),attention_mask=[1]*100)
        self.assertEqual(prompt_tokens(DictTokenizer(),[]),100)

    def fixture(self,root):
        refs=[dict(trace_id='T',through_step=i,label=label,packet_sha256='unused')
              for i,label in [(8,'FAILURE'),(16,'NO_FAILURE'),(24,'UNCERTAIN'),(32,'NO_FAILURE')]]
        qs=[]
        for r in refs:
            messages=[dict(role='user',content='visible source only')]
            qs.append(dict(key='T:'+str(r['through_step']),trace_id='T',through_step=r['through_step'],
                arm='fixed_pair',prompt_sha256=digest(messages),messages=messages,
                memory_tokens=1,prompt_tokens=1,historical_source_ids=[],recent_source_ids=[r['through_step']]))
        write_lines(root/'requests.jsonl',qs);write_lines(root/'scoring_only/references.jsonl',refs)
        save(root/'protocol.json',dict(implementation_sha256=implementation(),history_budget=3072,context_limit=12288,
            files={n:sha(root/n) for n in ('requests.jsonl','scoring_only/references.jsonl')}))
        return qs

    def test_finite_labels_require_complete_eos(self):
        grammar=LabelGrammar(CharTokenizer())
        for label in LABELS:
            ids=[ord(c) for c in label]
            self.assertEqual(grammar.finish(ids+[0]),label)
            with self.assertRaises(ValueError):grammar.finish(ids)
        self.assertNotIn(ord('X'),grammar.allowed([]))

    def test_past_views_do_not_change_when_future_appended(self):
        tok=CharTokenizer();steps=[dict(step_id=i,action='read f.py',observation='content') for i in range(1,10)]
        before=memory_views(tok,steps[:8],budget=1800)
        steps.append(dict(step_id=10,action='FUTURE',observation='future result'))
        self.assertEqual(before,memory_views(tok,steps[:8],budget=1800))
        self.assertNotIn('FUTURE',str(before))

    def test_structural_conditions_share_facts_and_budget(self):
        tok=CharTokenizer();steps=[dict(step_id=i,action='open src/a.py',observation='seen') for i in range(1,30)]
        views=memory_views(tok,steps,budget=1000)
        ids=[views[a]['source_ids'] for a in ARMS if a!='window']
        self.assertTrue(all(x==ids[0] for x in ids));self.assertTrue(all(v['tokens']<=1000 for v in views.values()))

    def test_plan_middle_completion_preserved(self):
        text=json.dumps(dict(task_list=[dict(title='part '+str(i),status='done',notes='n'*80) for i in range(7)]))
        excerpt=action_excerpt(CharTokenizer(),text,20)
        self.assertIn('part 3',excerpt);self.assertIn('done',excerpt)
        self.assertIn('EXPLICIT OMISSION',excerpt)

    def test_missing_positive_is_false_negative_not_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'input';out=Path(d)/'output';self.fixture(root)
            report=score(root,out);m=report['arms']['fixed_pair']
            self.assertEqual(m['fn'],1);self.assertEqual(m['tn'],2);self.assertEqual(m['fp'],0)
            self.assertEqual(m['uncertain_reference'],1);self.assertEqual(m['missing'],4)
            self.assertFalse(report['complete'])

    def test_abstention_is_not_correct_positive_and_reference_uncertainty_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'input';out=Path(d)/'output';qs=self.fixture(root)
            write_lines(out/'results.jsonl',[dict(key=q['key'],prompt_sha256=q['prompt_sha256'],
                status='valid',label='UNCERTAIN',seconds=0) for q in qs])
            m=score(root,out)['arms']['fixed_pair']
            self.assertEqual(m['fn'],1);self.assertEqual(m['model_abstentions'],4)
            self.assertEqual(m['tp']+m['fp']+m['tn']+m['fn'],3)

    def test_recovered_checkpoint_can_be_negative(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'input';out=Path(d)/'output';qs=self.fixture(root)
            write_lines(out/'results.jsonl',[dict(key=q['key'],prompt_sha256=q['prompt_sha256'],
                status='valid',label='FAILURE' if i==0 else 'NO_FAILURE',seconds=0) for i,q in enumerate(qs)])
            m=score(root,out)['arms']['fixed_pair'];self.assertEqual(m['f1'],1);self.assertEqual(m['tn'],2)

    def test_duplicate_and_foreign_results_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'input';out=Path(d)/'output';qs=self.fixture(root)
            row=dict(key=qs[0]['key'],prompt_sha256=qs[0]['prompt_sha256'],status='valid',label='NO_FAILURE')
            write_lines(out/'results.jsonl',[row,row])
            with self.assertRaises(ValueError):load_results(root,out)
            row['key']='foreign';write_lines(out/'results.jsonl',[row])
            with self.assertRaises(ValueError):load_results(root,out)

    def test_frozen_reference_change_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            (root/'scoring_only/references.jsonl').write_text('{}\n')
            with self.assertRaises(ValueError):validate(root)

    def test_no_positive_recall_is_undefined(self):
        m=metrics([dict(truth='NO_FAILURE',alarm=False)])
        self.assertIsNone(m['recall']);self.assertIsNone(m['f1']);self.assertEqual(m['accuracy'],1)


if __name__=='__main__':unittest.main()
