import copy
import json
import tempfile
import unittest
from pathlib import Path

from segmenter.memory_representation_pilot import (build, validate, pack, requests, parse_answer,
                                                  lines, save, sha, MEMORY_ARMS)
from segmenter.memory_representation_pilot import input_ids, summarize
from collections import UserDict


class Tokenizer:
    """Character tokenizer: makes budget violations and omissions easy to inspect."""
    def encode(self,text,add_special_tokens=False):return list(text)
    def decode(self,tokens):return ''.join(tokens)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        (self.root/'sources').mkdir()
        self.steps=[dict(step_id=i,available_at_step=i,action='pytest -q' if i==8 else f'cat file{i}.py',
                         observation=f'output {i}') for i in range(1,82)]
        (self.root/'sources/T01.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in self.steps),encoding='utf-8')
        save(self.root/'selection.json',dict(trajectories=[dict(trace_id='T01',steps=81,
                                                             stream_file='sources/T01.jsonl')]))
        save(self.root/'tasks/T01.json',dict(instruction='Fix the code, keep the interface.'))
        save(self.root/'ai_memory_spec.json',dict(traces={'T01':[[1,'Fix the code'],[65,'Check interface compatibility']]}))
        build(self.root)

    def tearDown(self):self.tmp.cleanup()

    def test_controlled_arms_have_identical_facts_and_real_budget(self):
        ff=list(lines(self.root/'facts.jsonl'))
        pp=pack(Tokenizer(),self.steps,ff,1500)
        identities=[pp[a]['fact_ids'] for a in MEMORY_ARMS]
        self.assertTrue(all(ids==identities[0] for ids in identities))
        self.assertTrue(all(p['memory_tokens']<=1500 for p in pp.values()))
        self.assertNotIn('pytest -q',pp['masked']['text'])  # old step is outside recent tail
        self.assertIn('organizer_goal',pp['structured_subgoal']['text'])

    def test_future_sentinel_never_changes_earlier_replay(self):
        before=[r for r in requests(self.root,Tokenizer(),[1500]) if r['step']==24]
        mutated=copy.deepcopy(self.steps);mutated[79]['observation']='FUTURE_SECRET_AND_GOLD_LABEL'
        (self.root/'sources/T01.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in mutated),encoding='utf-8')
        after=[r for r in requests(self.root,Tokenizer(),[1500]) if r['step']==24]
        self.assertEqual(before,after)
        self.assertNotIn('FUTURE_SECRET',json.dumps(after))

    def test_source_mutation_is_detected(self):
        with (self.root/'sources/T01.jsonl').open('a',encoding='utf-8') as stream:stream.write('{}\n')
        with self.assertRaisesRegex(ValueError,'Frozen input changed'):validate(self.root)

    def test_replay_consumes_all_records_and_does_not_add_eof_checkpoint(self):
        rr=list(requests(self.root,Tokenizer(),[1500]))
        self.assertEqual(sorted({r['step'] for r in rr}),list(range(24,81,8)))
        self.assertTrue(all(r['records_consumed']==r['step'] for r in rr))
        self.assertNotIn(81,{r['step'] for r in rr})
        for r in rr:
            self.assertTrue(all(s<r['step'] for s in r['evidence_steps']))

    def test_reference_checks_reject_future_or_unseen_steps(self):
        r=dict(step=24,evidence_steps=[20,21])
        with self.assertRaisesRegex(ValueError,'unavailable'):
            parse_answer('{"alert":true,"suspect_steps":[5],"evidence_steps":[25],"reason":"bad"}',r)
        with self.assertRaisesRegex(ValueError,'lacks references'):
            parse_answer('{"alert":true,"suspect_steps":[],"evidence_steps":[],"reason":"bad"}',r)
        answer=parse_answer('{"alert":null,"suspect_steps":[],"evidence_steps":[],"reason":"insufficient"}',r)
        self.assertIsNone(answer['alert'])

    def test_function_changes_do_not_force_subgoal_changes(self):
        ff=list(lines(self.root/'facts.jsonl'))
        a=next(f for f in ff if f['step_id']==7)
        b=next(f for f in ff if f['step_id']==8)
        self.assertNotEqual(a['functional_group'],b['functional_group'])
        self.assertEqual(a['subgoal_group'],b['subgoal_group'])

    def test_tokenizer_mapping_is_not_counted_as_two_dictionary_keys(self):
        value=UserDict({'input_ids':[[1,2,3,4]],'attention_mask':[[1,1,1,1]]})
        self.assertEqual(input_ids(value),[1,2,3,4])

    def test_report_keeps_failed_missing_and_abstentions_in_denominators(self):
        out=self.root/'out';out.mkdir()
        rr=[]
        for i,arm in enumerate(['prose','bullets','structured_fixed'],24):
            rr.append(dict(key=f'T01:{i}:1024:{arm}',trace_id='T01',step=i,budget=1024,arm=arm,
                           prompt_tokens=200,memory_tokens=100))
        (out/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr),encoding='utf-8')
        results=[dict(key=rr[0]['key'],status='valid',answer=dict(alert=None),seconds=1),
                 dict(key=rr[1]['key'],status='failed',error='truncated')]
        (out/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in results),encoding='utf-8')
        save(self.root/'scoring_only/retrospective_labels.json',[dict(trace_id='T01',incorrect_steps=[10])])
        report=summarize(self.root,out)
        byarm={r['arm']:r for r in report['metrics']}
        self.assertEqual(byarm['prose']['abstained'],1)
        self.assertEqual(byarm['bullets']['failed'],1)
        self.assertEqual(byarm['structured_fixed']['missing'],1)
        self.assertEqual(sum(r['expected'] for r in report['metrics']),3)


if __name__=='__main__':unittest.main()
