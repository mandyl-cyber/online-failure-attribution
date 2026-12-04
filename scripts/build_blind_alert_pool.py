"""Mix long-source cohorts behind neutral IDs; keep outcome/source only in admin."""
import argparse
from copy import deepcopy
import hashlib
from pathlib import Path

from segmenter.alert_annotation_pilot import read,save,sha,validate,code_sha


def build(parents,out):
    if out.exists():raise ValueError('Refusing to overwrite a blind pool')
    exclusions=[];records=[];files={};selection=[];groups=set();content=set();reviewed_excluded=[]
    for parent in parents:
        validate(parent);protocol=read(parent/'protocol.json');exclusions.append(set(protocol['excluded_task_groups']))
        for record in read(parent/'admin/registry.json'):
            exposed=False
            for folder in ('reviews','ai_reviews'):
                form=parent/folder/(record['trace_id']+'.json')
                if form.exists() and any(r.get('reviewed') for r in read(form)['checkpoints']):exposed=True
            if exposed:
                reviewed_excluded.append(record['task_group']);continue
            if record['task_group'] in groups or record['content_sha256'] in content:raise ValueError('Parent cohorts overlap')
            groups.add(record['task_group']);content.add(record['content_sha256'])
            opaque='B'+hashlib.sha256(('blind-alert-pool-v1:'+record['task_group']).encode()).hexdigest()[:12]
            r=deepcopy(record);r.update(trace_id=opaque,parent_pack=str(parent).replace('\\','/'),parent_trace_id=record['trace_id'])
            base='locked_material' if record['split']=='locked_test' else 'review_material'
            r['source_file']=f'{base}/{opaque}/steps.jsonl';r['task_file']=f'{base}/{opaque}/task.json'
            for key in ('source_file','task_file'):
                payload=(parent/record[key]).read_bytes();target=out/r[key];target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(payload)
                files[r[key]]=sha(target)
                if files[r[key]]!=protocol['files'][record[key]]:raise ValueError('Source copy changed')
            records.append(r);selection.append({k:r[k] for k in ('trace_id','split','records','checkpoints')})
            if r['split']!='locked_test':save(out/f'reviews/{opaque}.json',dict(trace_id=opaque,split=r['split'],reference_type='unreviewed_template_not_gold',exposures=[],
                checkpoints=[dict(through_step=i,decision='UNREVIEWED',reviewed=False,reviewer=None,reviewer_type=None,packet_sha256=None,reason='',risk_events=[]) for i in r['checkpoints']]))
    # Both public selection and API/replay iteration order must be outcome-neutral.
    records.sort(key=lambda r:r['trace_id'])
    save(out/'admin/registry.json',records);save(out/'selection.json',sorted(selection,key=lambda r:r['trace_id']))
    save(out/'admin/pool_audit.json',dict(parent_protocols={str(p).replace('\\','/'):sha(p/'protocol.json') for p in parents},
        excluded_previously_reviewed_tasks=reviewed_excluded,source_copy_integrity='passed',
        blinding='Public IDs and prefix packets omit cohort, outcome, original trace ID and source. Admin mapping remains accessible by convention, not cryptographic secrecy.',
        warning='Developer knows sampling design; independent semantic adjudication has not happened',new_verifier_calls=0))
    for name in ('admin/registry.json','selection.json','admin/pool_audit.json'):files[name]=sha(out/name)
    excluded=set.intersection(*exclusions) if exclusions else set();excluded.update(reviewed_excluded)
    save(out/'protocol.json',dict(version='source-neutral-long-alert-pool-v1',minimum_records=80,maximum_records=400,
        implementation_sha256=code_sha(),builder_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        excluded_task_groups=sorted(excluded),files=files,alarm_references='NONE: pending review',
        normal_negative_warning='Successful terminal outcome is not a benign reference',new_verifier_calls=0))
    result=validate(out);print(result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',action='append',type=Path)
    p.add_argument('--out',type=Path,default=Path('pilot/failure_alert_eval_blind_v1'))
    a=p.parse_args();build(a.parent or [Path('pilot/failure_alert_eval_external_v1'),Path('pilot/failure_alert_eval_success_v1')],a.out)
