"""Pinned, bounded Nebius SWE source audit/export; no LLM or logged command execution."""
import argparse
from collections import Counter,defaultdict
import hashlib
import re
from pathlib import Path
import urllib.request

from segmenter.alert_annotation_pilot import (read,lines,save,write_lines,sha,digest,
    task_group,allocate,code_sha,validate)

REVISION='68195a1450865274106246d0d0296a1d6807b88e'
SHARD='data/train-00000-of-00012.parquet'
SHARD_BYTES=89182938
SHARD_SHA='5a395e8c7bb8ddc4b8f4d268506b3a0e2cf9b5ec3922600117322fe788067a13'
DATASET='nebius/SWE-agent-trajectories'


def fetch(cache):
    cache.mkdir(parents=True,exist_ok=True);path=cache/Path(SHARD).name
    if not path.exists():
        temporary=path.with_suffix(path.suffix+'.pending');size=0
        with urllib.request.urlopen(f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SHARD}',timeout=45) as source,temporary.open('wb') as dest:
            while True:
                block=source.read(1024*1024)
                if not block:break
                size+=len(block)
                if size>SHARD_BYTES:raise ValueError('Pinned shard size exceeded')
                dest.write(block)
        if size!=SHARD_BYTES or sha(temporary)!=SHARD_SHA:raise ValueError('Pinned shard checksum mismatch')
        temporary.replace(path)
    if path.stat().st_size!=SHARD_BYTES or sha(path)!=SHARD_SHA:raise ValueError('Cached shard checksum mismatch')
    snapshot=dict(dataset=DATASET,revision=REVISION,path=SHARD,sha256=SHARD_SHA,size=SHARD_BYTES)
    save(cache/'source_snapshot.json',snapshot)
    return path,snapshot


def normalize(row):
    trajectory=row['trajectory']
    if not isinstance(trajectory,list) or len(trajectory)<3:raise ValueError('Trajectory is not a message list')
    if trajectory[0]['role']!='system' or trajectory[1]['role']!='user':raise ValueError('Initial role contract differs')
    system=trajectory[0].get('system_prompt');instruction=trajectory[1].get('text')
    if not isinstance(system,str) or not isinstance(instruction,str) or not instruction.strip():raise ValueError('Visible initial instructions missing')
    task='AGENT OPERATING CONTEXT\n'+system+'\nTASK INSTRUCTION\n'+instruction
    steps=[];pending=None;index=2
    while index<len(trajectory):
        msg=trajectory[index]
        if msg['role']!='ai' or not isinstance(msg.get('text'),str):raise ValueError('Expected an agent action message')
        text=msg['text'];blocks=re.findall(r'```[^\r\n`]*\r?\n(.*?)```',text,re.S)
        if len(blocks)!=1 or not blocks[0].strip():raise ValueError('Ambiguous/missing fenced action; never guess or concatenate')
        action=blocks[0]
        if index+1==len(trajectory):
            pending=dict(native_index=index,action_sha256=hashlib.sha256(action.encode()).hexdigest(),
                kind='terminal_submit_control' if action.strip()=='submit' else 'unobserved_agent_action',
                status='No observation recorded; excluded from completed action-observation timeline. Submit control is distinct from an unfinished tool call.')
            break
        observation=trajectory[index+1]
        if observation['role']!='user' or not isinstance(observation.get('text'),str):raise ValueError('Missing/non-string action observation')
        i=len(steps)+1
        steps.append(dict(step_id=i,action=action,observation=observation['text'],available_at_step=i,
            native_index=index,native_observation_index=index+1,
            native_agent_message_sha256=digest(msg),native_observation_sha256=digest(observation)))
        index+=2
    return task,steps,pending


def audit_and_prepare(cache,out,manifest,limit=60):
    if out.exists():raise ValueError('Refusing to overwrite an exported external pack')
    path,snapshot=fetch(cache)
    import pyarrow.parquet as pq
    # Exclude all known local SWE task groups, plus the API preview issue whose
    # content/outcome was inspected while developing the adapter.
    excluded={task_group(r['task_name']).casefold() for r in lines(manifest) if str(r.get('source_relpath','')).startswith('swe_raw/')}
    excluded.add('analogj__lexicon-336')
    candidates=defaultdict(list);counts=Counter();errors=Counter();row_index=0;metadata=[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=['instance_id','model_name','target','trajectory','exit_status']):
        for row in batch.to_pylist():
            idx=row_index;row_index+=1;counts['rows_scanned']+=1
            group=task_group(row['instance_id']).casefold()
            if group in excluded:counts['known_or_previewed_task_overlap']+=1;continue
            if len(row['trajectory'])<162:counts['too_few_messages_for_80_pairs']+=1;continue
            try:task,steps,pending=normalize(row)
            except (ValueError,TypeError,KeyError) as exc:errors[str(exc)]+=1;continue
            if not 80<=len(steps)<=400:counts['complete_pair_count_outside_80_400']+=1;continue
            if type(row['target'])!=bool:errors['Terminal outcome metadata is not boolean']+=1;continue
            fp=digest(dict(task=task,pairs=[(s['action'],s['observation']) for s in steps]))
            item=dict(row_index=idx,task_group=group,task_name=row['instance_id'],model=row['model_name'],terminal_solved=row['target'],
                records=len(steps),content_sha256=fp,tail_pending=pending,raw_row_sha256=digest(row),exit_status=row['exit_status'])
            metadata.append(item);candidates[group].append((item,task,steps));counts['eligible_runs']+=1
    selected=[]
    # First represent groups with any successful long run. Remaining slots go to
    # other groups. This is explicit outcome-enriched sampling, not deployment prevalence.
    for group,values in candidates.items():
        representative=min(values,key=lambda x:(not x[0]['terminal_solved'],x[0]['row_index']))
        selected.append(representative)
    ordered=sorted(selected,key=lambda x:hashlib.sha256(('external-alert-v1'+x[0]['task_group']).encode()).hexdigest())
    successes=[x for x in ordered if x[0]['terminal_solved']];failures=[x for x in ordered if not x[0]['terminal_solved']]
    take_success=min(len(successes),limit//2)
    chosen=successes[:take_success]+failures[:limit-take_success]
    if len(chosen)<min(limit,len(ordered)):
        chosen+=successes[take_success:take_success+limit-len(chosen)]
    if len(chosen)<min(limit,len(ordered)):
        chosen+=failures[limit-take_success:limit-take_success+limit-len(chosen)]
    records=[];exports={};seen=set()
    for item,task,steps in chosen:
        if item['content_sha256'] in seen:continue
        seen.add(item['content_sha256']);tid=f'N{len(records)+1:03d}'
        r=dict(item,trace_id=tid,agent='SWE-agent (Nebius fenced-message source)',
            provenance=dict(kind='native_alternating_action_observation_messages',**snapshot,parquet_row=item['row_index'],
                normalization='One unambiguous fenced command per ai message paired with following user observation; thought excluded; final unobserved action never padded'),
            nonempty_actions=sum(bool(s['action'].strip()) for s in steps),observed_empty_outputs=sum(s['observation']=='' for s in steps))
        records.append(r);exports[tid]=(task,steps)
    splits=allocate(records,seed='external-alert-v1');files={};public=[]
    for r in records:
        tid=r['trace_id'];r['split']=splits[tid];task,steps=exports[tid]
        prefix='locked_material' if r['split']=='locked_test' else 'review_material'
        r['source_file']=f'{prefix}/{tid}/steps.jsonl';r['task_file']=f'{prefix}/{tid}/task.json'
        checkpoints=list(range(8,len(steps)+1,8))
        if checkpoints[-1]!=len(steps):checkpoints.append(len(steps))
        r['checkpoints']=checkpoints
        write_lines(out/r['source_file'],steps);save(out/r['task_file'],dict(instruction=task,observed_at_step=0))
        for name in (r['source_file'],r['task_file']):files[name]=sha(out/name)
        public.append({k:r[k] for k in ('trace_id','split','records','nonempty_actions','observed_empty_outputs','checkpoints')})
        if r['split']!='locked_test':save(out/f'reviews/{tid}.json',dict(trace_id=tid,split=r['split'],reference_type='unreviewed_template_not_gold',exposures=[],
            checkpoints=[dict(through_step=i,decision='UNREVIEWED',reviewed=False,reviewer=None,reviewer_type=None,packet_sha256=None,reason='',risk_events=[]) for i in checkpoints]))
    save(out/'admin/registry.json',records);save(out/'selection.json',public);save(out/'admin/source_snapshot.json',snapshot)
    source_audit=dict(counts=counts,rejected_normalization_reasons=errors,eligible_task_groups=len(candidates),
        eligible_run_outcomes=dict(Counter(str(m['terminal_solved']) for m in metadata)),
        groups_with_successful_long_run=sum(any(x[0]['terminal_solved'] for x in vs) for vs in candidates.values()),
        exported_task_groups=len(records),exported_records=sum(r['records'] for r in records),
        normalized_pair_min=min((r['records'] for r in records),default=None),normalized_pair_max=max((r['records'] for r in records),default=None),
        splits={s:dict(trajectories=sum(r['split']==s for r in records),terminal_outcomes=dict(Counter(str(r['terminal_solved']) for r in records if r['split']==s))) for s in ('calibration','selection','locked_test')},
        sampling='First pinned shard only; one run per task; successful-long groups enriched up to half when available; deterministic hashed task order',
        selection_scope='Source-acquisition pilot, not representative of all 80k traces or deployment',
        non_observed_terminal_action_count=sum(r['tail_pending'] is not None for r in records),new_verifier_calls=0)
    source_audit['non_observed_terminal_kinds']=dict(Counter(r['tail_pending']['kind'] for r in records if r['tail_pending']))
    save(out/'admin/source_audit.json',source_audit)
    for name in ('admin/registry.json','selection.json','admin/source_snapshot.json','admin/source_audit.json'):files[name]=sha(out/name)
    save(out/'protocol.json',dict(version='external-swe-alert-source-v1',tier='strict_complete_pairs_80_400',minimum_records=80,maximum_records=400,
        purpose='Independent long source candidates for evaluation annotation only; no training and no alarm gold yet',
        strict_new_long_requirement_met=bool(records),alarm_references='NONE: reviews pending',excluded_task_groups=sorted(excluded),
        known_task_manifest_sha256=sha(manifest),implementation_sha256=code_sha(),
        importer_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),files=files,
        locked_access='Existing prefix API refuses locked_test',new_verifier_calls=0))
    result=validate(out);print(source_audit);print(result);return result


def audit_export(cache,out):
    validate(out);path,snapshot=fetch(cache);registry=read(out/'admin/registry.json')
    if snapshot!=read(out/'admin/source_snapshot.json'):raise ValueError('Source snapshot changed')
    expected={r['row_index']:r for r in registry};passed=[];offset=0
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=['instance_id','model_name','target','trajectory','exit_status']):
        for row in batch.to_pylist():
            index=offset;offset+=1
            if index not in expected:continue
            r=expected[index];task,steps,pending=normalize(row)
            if digest(row)!=r['raw_row_sha256'] or steps!=list(lines(out/r['source_file'])) or task!=read(out/r['task_file'])['instruction'] or pending!=r['tail_pending']:
                raise ValueError('Export differs from pinned source row: '+str(index))
            passed.append(r['trace_id'])
    if len(passed)!=len(registry):raise ValueError('Export row missing from pinned shard')
    result=dict(native_round_trip_trajectories=len(passed),source_shard_sha256=SHARD_SHA,source_revision=REVISION,
        source_steps='Exact fenced action plus following observed user text; not message-count inflation',
        terminal_actions='No missing observation is padded',new_verifier_calls=0)
    save(cache/'export_round_trip.json',result);print(result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('out/nebius_source_audit_v1'))
    p.add_argument('--out',type=Path,default=Path('pilot/failure_alert_eval_external_v1'))
    p.add_argument('--known-manifest',type=Path,default=Path('codetrace_bench/bench_manifest.full.jsonl'))
    p.add_argument('--limit',type=int,default=60)
    p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    if a.limit<3:p.error('--limit must be at least three')
    if a.audit_only:audit_export(a.cache,a.out)
    else:audit_and_prepare(a.cache,a.out,a.known_manifest,a.limit)
