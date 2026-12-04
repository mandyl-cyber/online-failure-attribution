import copy
import hashlib
import json
import unittest

from segmenter.action_effect_memory import ActionEffectMemory,cards_from_stage_job,render_pairs,select_sources,resolve_view_sources
from segmenter.phase1_memory_study import unit_text
from segmenter.phase1_7b_followup import decode,assess


class Tokenizer:
    def encode(self,text,add_special_tokens=False):return list(text)


class MemoryTests(unittest.TestCase):
    def test_goal_is_not_citable_and_resolved_source_has_original_receipt(self):
        m=ActionEffectMemory();m.observe(1,'pytest','failed');m.observe(2,'edit','applied')
        before=m.view(2,Tokenizer(),budget=3000)
        m.seal(1,1,goal='Repair the failure (unverified goal)')
        after=m.view(2,Tokenizer(),budget=3000,grouping='stage')
        self.assertIn('GOAL_001',after['memory'])
        self.assertNotIn('GOAL_001',after['evidence_records'])
        resolved=resolve_view_sources(after,[1])[0]
        self.assertEqual(resolved['source_receipt']['sha256'],m.steps[1]['sha256'])
        self.assertEqual(resolved['view_sha256'],after['view_sha256'])
        self.assertEqual(before,m.view(2,Tokenizer(),budget=3000,publication_revision=before['publication_revision']))
        self.assertEqual(m.snapshot(),ActionEffectMemory.restore(m.snapshot()).snapshot())

    def store(self,n=4):
        m=ActionEffectMemory()
        for i in range(1,n+1):m.observe(i,'read file','observed result '+str(i))
        return m

    def test_shared_renderer_matches_original_tested_pair_representation(self):
        rr=[dict(id='STEP_001',step=1,kind='observed_output',summary='A test ran.',action='pytest',observation='10 passed',objects=['x.py'],fixed=0,subgoal=0,functional=0)]
        text,spans=render_pairs(rr)
        self.assertEqual(text,unit_text(rr,'fixed_action_effect',[]))
        self.assertIn('observation: 10 passed',spans['STEP_001'])

    def test_source_receipts_are_immutable_and_empty_differs_from_missing(self):
        m=ActionEffectMemory();m.observe(1,'read','')
        self.assertFalse(m.observe(1,'read',''))
        with self.assertRaises(ValueError):m.observe(1,'read',None)
        with self.assertRaises(ValueError):m.observe(3,'read','result')

    def test_same_step_late_publication_does_not_rewrite_earlier_view(self):
        m=self.store();old=m.view(4,Tokenizer(),budget=3000);revision=m.revision
        m.seal(1,3)
        new=m.view(4,Tokenizer(),budget=3000)
        self.assertNotEqual(old['memory'],new['memory'])
        self.assertEqual(old,m.view(4,Tokenizer(),budget=3000,publication_revision=revision))
        restored=ActionEffectMemory.restore(m.snapshot())
        self.assertEqual(old,restored.view(4,Tokenizer(),budget=3000,publication_revision=revision))

    def test_no_future_source_no_backdated_stage_and_duplicate_stage_is_idempotent(self):
        m=self.store();m.seal(1,3)
        self.assertNotIn('STEP_004',m.view(4,Tokenizer(),budget=3000)['evidence_records'])
        m.observe(5,'read','later');self.assertFalse(m.seal(1,3))
        with self.assertRaises(ValueError):m.seal(4,4,published_at=4)
        with self.assertRaises(ValueError):m.seal(4,6)

    def test_links_recompute_cross_unit_and_restore_exactly(self):
        rr=[dict(id=f'STEP_{i:03d}',step=i,kind='observed_output',summary='result',action='read',observation='observed',objects=[],fixed=(i-1)//8,subgoal=0,functional=0) for i in (1,9)]
        link={'from':'STEP_001','to':'STEP_009','relation':'checks','cross_unit':True}
        self.assertIn('TYPED EVIDENCE',render_pairs(rr,'fixed',[link],True)[0])
        self.assertNotIn('TYPED EVIDENCE',render_pairs(rr,'subgoal',[link],True)[0])
        m=self.store();m.add_link(1,3,'same object');self.assertFalse(m.add_link(1,3,'same object'))
        self.assertEqual(m.snapshot(),ActionEffectMemory.restore(m.snapshot()).snapshot())
        broken=copy.deepcopy(m.snapshot());broken['state']['steps'][0]['observation']='changed'
        with self.assertRaises(ValueError):ActionEffectMemory.restore(broken)

    def test_stage_job_adapter_verifies_hash_and_does_not_infer_success(self):
        def evidence(field,text):return dict(source_step_id=1,field=field,text=text,availability_seq=1,content_sha256=hashlib.sha256(text.encode()).hexdigest())
        job=dict(stage=dict(start_step_id=1,end_step_id=1),detected_at_seq=1,evidence=[evidence('action','read'),evidence('observation','')])
        self.assertEqual(cards_from_stage_job(job)[0]['observation'],'')
        m=ActionEffectMemory();m.observe(1,'read','');m.publish_stage_job(job)
        bad=copy.deepcopy(job);bad['evidence'][0]['text']='changed'
        with self.assertRaises(ValueError):cards_from_stage_job(bad)
        bad=copy.deepcopy(job);bad['evidence'][0]['availability_seq']=2
        with self.assertRaises(ValueError):cards_from_stage_job(bad)

    def test_budget_and_source_selection_support_long_ids(self):
        m=ActionEffectMemory(start=1000);m.observe(1000,'read','valid result');m.observe(1001,'read','current')
        view=m.view(1001,Tokenizer(),budget=1000)
        self.assertLessEqual(view['memory_tokens'],1000)
        self.assertEqual(select_sources([1000],view['evidence_records'])[0]['step_id'],'STEP_1000')
        with self.assertRaises(ValueError):select_sources([1001],view['evidence_records'])


class ReadoutTests(unittest.TestCase):
    def query(self):return dict(evidence_records={'STEP_060':'actual source result'})

    def test_no_model_quote_generation_and_both_protocols_use_same_id_criterion(self):
        ref=dict(answer='SUPPORTED',required_steps=['STEP_060']);q=self.query()
        new=dict(raw=json.dumps(dict(answer='SUPPORTED',steps=[60])),usage={})
        old=dict(raw=json.dumps(dict(answer='SUPPORTED',evidence=[dict(step_id='STEP_060',quote='not a literal quote')],alarm='NO_SUPPORTED_CONCERN',reason='test')),usage={})
        self.assertTrue(assess(new,q,ref)['id_grounded'])
        self.assertTrue(assess(old,q,ref,True)['id_grounded'])
        self.assertEqual(decode(new['raw'],q)['resolved_evidence'][0]['displayed_record'],'actual source result')

    def test_future_or_code_line_ids_bools_and_duplicate_json_keys_are_rejected(self):
        for raw in ['{"answer":"SUPPORTED","steps":[430]}','{"answer":"SUPPORTED","steps":[true]}','{"answer":"SUPPORTED","answer":"CONTRADICTED","steps":[60]}']:
            with self.assertRaises(ValueError):decode(raw,self.query())

    def test_unknown_missing_and_truncation_cannot_count_as_correct(self):
        ref=dict(answer='SUPPORTED',required_steps=['STEP_060']);q=self.query()
        self.assertFalse(assess(None,q,ref)['id_grounded'])
        self.assertFalse(assess(dict(raw='{"answer":"UNKNOWN","steps":[]}',usage={}),q,ref)['id_grounded'])
        self.assertFalse(assess(dict(raw='{"answer":"SUPPORTED","steps":[60]}',usage=dict(finish_reason='length')),q,ref)['valid'])


if __name__=='__main__':unittest.main()
