import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from segmenter.alert_annotation_pilot import task_group,allocate,save,write_lines,sha,packet,check_review,normalize,prepare,read


class AlertAnnotationTests(unittest.TestCase):
    def test_version_variants_and_scaffolds_share_task_group(self):
        name='ansible__ansible-'+'a'*40
        self.assertEqual(task_group('instance_'+name+'-v'+'b'*40),task_group(name+'-v'+'c'*40))
        self.assertEqual(task_group('huggingface__transformers-13989'),'huggingface__transformers-13989')

    def test_split_is_deterministic_and_never_duplicates_a_group(self):
        rows=[dict(trace_id=str(i),task_group=str(i),terminal_solved=i%2==0) for i in range(12)]
        a=allocate(rows);self.assertEqual(a,allocate(list(reversed(rows))))
        self.assertEqual(set(a),{r['trace_id'] for r in rows})
        self.assertEqual(set(a.values()),{'calibration','selection','locked_test'})

    def fixture(self,root):
        write_lines(root/'source.jsonl',[dict(step_id=i,action='read',observation='',available_at_step=i,native_index=i-1) for i in range(1,5)])
        save(root/'task.json',dict(instruction='Fix the requested behavior'))
        record=dict(trace_id='A001',split='selection',records=4,source_file='source.jsonl',task_file='task.json')
        save(root/'admin/registry.json',[record]);save(root/'protocol.json',dict(files={n:sha(root/n) for n in ['source.jsonl','task.json']}))
        return record

    def test_prefix_packet_excludes_future_outcomes_and_preserves_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            view=packet(root,'A001',2)
            self.assertEqual([s['step_id'] for s in view['steps']],[1,2])
            self.assertEqual(view['steps'][0]['observation'],'')
            self.assertNotIn('records',view);self.assertNotIn('terminal_solved',view)
            later=packet(root,'A001',4);self.assertEqual(view['steps'],later['steps'][:2])
            self.assertEqual(view,packet(root,'A001',2))

    def test_locked_packet_and_tampered_sources_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=self.fixture(root)
            r['split']='locked_test';save(root/'admin/registry.json',[r])
            with self.assertRaises(ValueError):packet(root,'A001',2)
            r['split']='selection';save(root/'admin/registry.json',[r])
            write_lines(root/'source.jsonl',[])
            with self.assertRaises(ValueError):packet(root,'A001',2)

    def test_pending_is_not_negative_and_review_requires_bound_visible_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);view=packet(root,'A001',2)
            item=dict(through_step=2,decision='UNREVIEWED',reviewed=False)
            form=dict(trace_id='A001',checkpoints=[item]);save(root/'review.json',form)
            self.assertEqual(check_review(root,root/'review.json')['counts'],{'pending':1})
            item.update(reviewed=True,decision='WARN',reviewer_type='ai',reviewer='reviewer-A',reason='Visible conflict',packet_sha256=view['packet_sha256'],
                risk_events=[dict(event_id='R1',description='Conflict',task_requirement='Task constraint',alternative_evidence_sets=[[1]],earliest_identifiable_step=None)])
            form['exposures']=[dict(reviewer='reviewer-A',through_step=2,packet_sha256=view['packet_sha256'])]
            save(root/'review.json',form);self.assertEqual(check_review(root,root/'review.json')['counts'],{'WARN':1})
            bad=copy.deepcopy(form);bad['checkpoints'][0]['risk_events'][0]['alternative_evidence_sets']=[[3]];save(root/'review.json',bad)
            with self.assertRaises(ValueError):check_review(root,root/'review.json')
            bad=copy.deepcopy(form);bad['checkpoints'][0]['risk_events'][0]['earliest_identifiable_step']=1;save(root/'review.json',bad)
            with self.assertRaises(ValueError):check_review(root,root/'review.json')

    def test_missing_native_observation_is_not_silently_empty(self):
        row=dict(agent='SWE-agent',step_count=1,artifact_path='a')
        with patch('segmenter.alert_annotation_pilot.archive_trajectory',return_value=(dict(trajectory=[dict(action='read')]),'a','hash')):
            with self.assertRaises(ValueError):normalize(row,Path('.'))

    def test_strict_long_zero_is_reported_without_lowering_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);row=dict(task_name='new-task',step_count=60,source_relpath='swe_raw/example',agent='OpenHands',solved=True)
            for name in ['bench_manifest.verified.jsonl','bench_manifest.full.jsonl']:write_lines(root/name,[row])
            save(root/'previous.json',dict(trajectories=[]))
            result=prepare(root,root/'strict',root/'previous.json','strict_long_80_plus')
            self.assertEqual(result['trajectories'],0)
            self.assertEqual(read(root/'strict/protocol.json')['preparation_status'],'no_eligible_new_tasks')


if __name__=='__main__':unittest.main()
