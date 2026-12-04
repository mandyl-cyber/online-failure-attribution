from pathlib import Path
import tempfile
import unittest

from segmenter.alert_annotation_pilot import packet,read,save,write_lines,sha
from scripts.record_alert_ai_review import record
from scripts.prepare_swe_success_enrichment import fetch_shard


class AIReviewRecordTests(unittest.TestCase):
    def fixture(self,root):
        write_lines(root/'steps.jsonl',[dict(step_id=i,action='read',observation='result',available_at_step=i) for i in range(1,5)])
        save(root/'task.json',dict(instruction='Task'))
        save(root/'admin/registry.json',[dict(trace_id='T',split='selection',records=4,source_file='steps.jsonl',task_file='task.json')])
        save(root/'protocol.json',dict(files={name:sha(root/name) for name in ('steps.jsonl','task.json')}))
        save(root/'reviews/T.json',dict(trace_id='T',split='selection',exposures=[],checkpoints=[dict(through_step=i,reviewed=False,decision='UNREVIEWED') for i in (2,4)]))

    def test_preserves_previous_decision_and_always_marks_ai(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root);view=packet(root,'T',2)
            record(root,'T',2,view['packet_sha256'],'CONTINUE','Visible ordinary exploration')
            first=read(root/'ai_reviews/T.json')['checkpoints'][0]
            self.assertEqual(first['reviewer_type'],'ai')
            self.assertFalse(read(root/'ai_reviews/T.json')['independently_adjudicated'])
            with self.assertRaises(ValueError):record(root,'T',2,view['packet_sha256'],'WARN','Changed after seeing more')
            record(root,'T',4,packet(root,'T',4)['packet_sha256'],'UNDETERMINED','Not enough evidence')
            self.assertEqual(first,read(root/'ai_reviews/T.json')['checkpoints'][0])

    def test_invalid_evidence_cannot_replace_previous_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            record(root,'T',2,packet(root,'T',2)['packet_sha256'],'CONTINUE','Ordinary exploration')
            before=(root/'ai_reviews/T.json').read_bytes()
            event=dict(event_id='R',description='Risk',task_requirement='Goal',alternative_evidence_sets=[[5]],earliest_identifiable_step=None)
            with self.assertRaises(ValueError):record(root,'T',4,packet(root,'T',4)['packet_sha256'],'WARN','Risk',[event])
            self.assertEqual(before,(root/'ai_reviews/T.json').read_bytes())

    def test_backward_exposure_and_wrong_packet_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root)
            with self.assertRaises(ValueError):record(root,'T',2,'wrong','CONTINUE','Reason')
            record(root,'T',4,packet(root,'T',4)['packet_sha256'],'CONTINUE','Reason')
            with self.assertRaises(ValueError):record(root,'T',2,packet(root,'T',2)['packet_sha256'],'CONTINUE','Reason')

    def test_download_bounds_and_bad_cache_refused_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for meta in [dict(path='../escape',size=1,sha256='a'*64),dict(path='data/train-00001-of-00012.parquet',size=101*1024*1024,sha256='a'*64)]:
                with self.assertRaises(ValueError):fetch_shard(root,meta)
            (root/'train-00001-of-00012.parquet').write_bytes(b'bad')
            with self.assertRaises(ValueError):fetch_shard(root,dict(path='data/train-00001-of-00012.parquet',size=3,sha256='a'*64))


if __name__=='__main__':unittest.main()
