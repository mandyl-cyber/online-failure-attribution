from pathlib import Path
import tempfile
import unittest

from segmenter.alert_annotation_pilot import save,write_lines,sha,digest,code_sha,read,packet
from scripts.build_blind_alert_pool import build


class BlindAlertPoolTests(unittest.TestCase):
    def parent(self,root,tid,group,split='selection',reviewed=False):
        steps=[dict(step_id=i,action='read',observation=group,available_at_step=i) for i in range(1,81)]
        task='Task '+group;sf='steps.jsonl';tf='task.json'
        write_lines(root/sf,steps);save(root/tf,dict(instruction=task))
        r=dict(trace_id=tid,task_group=group,records=80,split=split,source_file=sf,task_file=tf,checkpoints=[8,80],
            terminal_solved=tid.startswith('H'),content_sha256=digest(dict(task=task,pairs=[(s['action'],s['observation']) for s in steps])))
        save(root/'admin/registry.json',[r]);files={n:sha(root/n) for n in (sf,tf,'admin/registry.json')}
        save(root/'protocol.json',dict(minimum_records=80,maximum_records=400,excluded_task_groups=['known'],implementation_sha256=code_sha(),files=files))
        if reviewed:save(root/'ai_reviews'/f'{tid}.json',dict(checkpoints=[dict(reviewed=True)]))
        return r

    def test_pool_preserves_sources_and_hides_cohort_outcome_from_packets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.parent(root/'success','H001','g1');self.parent(root/'other','N003','g2',split='locked_test')
            build([root/'success',root/'other'],root/'pool')
            registry=read(root/'pool/admin/registry.json');public=read(root/'pool/selection.json')
            self.assertEqual([r['trace_id'] for r in registry],sorted(r['trace_id'] for r in registry))
            self.assertTrue(all(r['trace_id'].startswith('B') for r in public))
            self.assertTrue(all('terminal_solved' not in r and 'parent_trace_id' not in r for r in public))
            r=next(r for r in registry if r['split']=='selection');p=packet(root/'pool',r['trace_id'],8)
            self.assertNotIn('terminal_solved',str(p));self.assertNotIn('parent_pack',str(p));self.assertNotIn('H001',str(p))
            locked=next(r for r in registry if r['split']=='locked_test')
            with self.assertRaises(ValueError):packet(root/'pool',locked['trace_id'],8)

    def test_previously_reviewed_task_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.parent(root/'p','N002','seen',reviewed=True)
            result=build([root/'p'],root/'pool')
            self.assertEqual(result['trajectories'],0)
            self.assertEqual(read(root/'pool/admin/pool_audit.json')['excluded_previously_reviewed_tasks'],['seen'])

    def test_cross_cohort_task_overlap_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.parent(root/'p','H001','same');self.parent(root/'q','N003','same')
            with self.assertRaises(ValueError):build([root/'p',root/'q'],root/'pool')


if __name__=='__main__':unittest.main()
