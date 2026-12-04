"""Prepare source-audited alert evaluation materials, never execute logged tools.

Outcome metadata stays in admin files. No retrospective incorrect-step label is
an online alarm reference. Locked material is never emitted by the prefix API.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from scripts.prepare_memory_representation_pilot import archive_trajectory

DEFAULT=Path('pilot/failure_alert_eval_v1')


def encoded(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(encoded(value)).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def code_sha():return hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(encoded(value)+b'\n')
def write_lines(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as stream:
        for row in rows:stream.write(encoded(row)+b'\n')


def task_group(name):
    return re.sub(r'-v[0-9a-f]{7,}$','',str(name).removeprefix('instance_'))


def excluded_groups(previous):
    return {task_group(r['task_name']) for r in read(previous)['trajectories']}


def summarize(rows):
    return dict(trajectories=len(rows),task_groups=len({task_group(r['task_name']) for r in rows}),
        agents=dict(Counter(r['agent'] for r in rows)),terminal_outcomes=dict(Counter(str(r.get('solved')) for r in rows)))


def population(root,previous,out):
    excluded=excluded_groups(previous);report={}
    for name in ('bench_manifest.verified.jsonl','bench_manifest.full.jsonl'):
        path=root/name;rows=list(lines(path));swe=[r for r in rows if str(r.get('source_relpath','')).startswith('swe_raw/')]
        bands={}
        for low,high in ((0,49),(50,79),(80,1000000)):
            subset=[r for r in swe if low<=r['step_count']<=high]
            fresh=[r for r in subset if task_group(r['task_name']) not in excluded]
            bands[str(low)+'_'+str(high)]=dict(all=summarize(subset),not_in_previous_task_groups=summarize(fresh))
        report[name]=dict(sha256=sha(path),all_records=len(rows),swe=summarize(swe),length_bands=bands)
    result=dict(manifests=report,excluded_task_groups=sorted(excluded),previous_selection_sha256=sha(previous),
        count_unit='Manifest/native record count, not a common completed-tool-step count across scaffolds',
        terminal_outcome_warning='Terminal solved metadata is for distribution audit, never an alert reference',
        strict_long_requirement='At least 80 records and no overlap with previous task groups',new_model_calls=0)
    save(out/'population_audit.json',result);return result


def normalize(row,root):
    expected=row['step_count'];agent=row['agent']
    if agent=='SWE-agent':
        obj,member,fingerprint=archive_trajectory(root/row['artifact_path']);native=obj['trajectory']
        if len(native)!=expected:raise ValueError('Native count differs from manifest')
        if any(not isinstance(s.get('action'),str) or not isinstance(s.get('observation'),str) for s in native):raise ValueError('Missing/non-string native action or observation')
        steps=[dict(step_id=i+1,action=s['action'],observation=s['observation'],available_at_step=i+1,native_index=i) for i,s in enumerate(native)]
        task=next((m.get('content','') for m in obj.get('history',[]) if m.get('role')=='user'),'')
        provenance=dict(kind='native_sweagent_trajectory',member=member,content_sha256=fingerprint,artifact=row['artifact_path'])
    elif agent=='OpenHands':
        from segmenter.adapters.openhands import load_trajectory
        native,meta=load_trajectory(root/row['source_relpath'],expect_steps=expected)
        if meta.get('n_core',len(native))!=expected:raise ValueError('Converted count differs from manifest')
        native=native[:expected]
        if len(native)!=expected or any(not isinstance(s.action,str) or not isinstance(s.observation,str) for s in native):raise ValueError('Incomplete converted records')
        steps=[dict(step_id=i+1,action=s.action,observation=s.observation,available_at_step=i+1,native_index=s.idx) for i,s in enumerate(native)]
        task=meta.get('task','');source=Path(meta['source'])
        provenance=dict(kind='completion_history_offline_reconstruction',source=str(source).replace('\\','/'),content_sha256=sha(source),
            alignment='Manifest tool-count run selection; not a native live stream and not verified wall-clock alignment')
    else:
        raise ValueError('Scaffold normalization not validated for alert pilot: '+str(agent))
    if not isinstance(task,str) or not task.strip():raise ValueError('Initial task instruction missing')
    return task,steps,provenance


def choose_representatives(rows):
    bygroup=defaultdict(list)
    for row in rows:bygroup[task_group(row['task_name'])].append(row)
    # Prefer native supported scaffold, then length; never choose by error labels/outcome.
    return [sorted(group,key=lambda r:(0 if r['agent']=='SWE-agent' else 1,-r['step_count'],r['traj_id'])) for _,group in sorted(bygroup.items())]


def allocate(records,seed='alert-eval-v1'):
    result={};buckets=defaultdict(list)
    for r in records:buckets[str(r['terminal_solved'])].append(r)
    splits=('calibration','selection','locked_test');totals=Counter()
    for outcome,group in sorted(buckets.items()):
        own=Counter()
        for r in sorted(group,key=lambda r:hashlib.sha256((seed+r['task_group']).encode()).hexdigest()):
            split=min(splits,key=lambda s:(own[s],totals[s],splits.index(s)))
            result[r['trace_id']]=split;own[split]+=1;totals[split]+=1
    return result


def prepare(root,out,previous,tier):
    if out.exists():raise ValueError('Refusing to overwrite a frozen annotation pilot')
    excluded=excluded_groups(previous);manifest=root/'bench_manifest.verified.jsonl'
    low,high=(80,1000000) if tier=='strict_long_80_plus' else (50,79)
    rows=[r for r in lines(manifest) if str(r.get('source_relpath','')).startswith('swe_raw/') and low<=r['step_count']<=high and task_group(r['task_name']) not in excluded]
    population(root,previous,out/'admin');records=[];exports={};skipped=[];content_seen=set()
    for alternatives in choose_representatives(rows):
        for row in alternatives:
            try:
                task,steps,provenance=normalize(row,root)
                fingerprint=digest(dict(task=task,pairs=[(s['action'],s['observation']) for s in steps]))
                if fingerprint in content_seen:raise ValueError('Duplicate normalized task/content')
                tid=f'A{len(records)+1:03d}';content_seen.add(fingerprint)
                record=dict(trace_id=tid,task_group=task_group(row['task_name']),task_name=row['task_name'],trajectory_id=row['traj_id'],
                    agent=row['agent'],records=len(steps),nonempty_actions=sum(bool(s['action'].strip()) for s in steps),
                    observed_empty_outputs=sum(s['observation']=='' for s in steps),terminal_solved=row.get('solved'),
                    content_sha256=fingerprint,provenance=provenance)
                records.append(record);exports[tid]=(task,steps)
                print(json.dumps(dict(trace=tid,records=len(steps),scaffold=row['agent'])),flush=True);break
            except Exception as exc:skipped.append(dict(trajectory_id=row['traj_id'],task_group=task_group(row['task_name']),error=type(exc).__name__+': '+str(exc)))
    assignments=allocate(records);files={};public=[]
    for record in records:
        tid=record['trace_id'];split=assignments[tid];task,steps=exports[tid]
        prefix='locked_material' if split=='locked_test' else 'review_material'
        sourcefile=f'{prefix}/{tid}/steps.jsonl';taskfile=f'{prefix}/{tid}/task.json'
        write_lines(out/sourcefile,steps);save(out/taskfile,dict(instruction=task,observed_at_step=0))
        checkpoints=list(range(8,len(steps)+1,8))
        if not checkpoints or checkpoints[-1]!=len(steps):checkpoints.append(len(steps))
        record.update(split=split,source_file=sourcefile,task_file=taskfile,checkpoints=checkpoints)
        public.append({k:record[k] for k in ('trace_id','split','records','nonempty_actions','observed_empty_outputs','checkpoints')})
        if split!='locked_test':
            form=dict(trace_id=tid,split=split,reference_type='unreviewed_template_not_gold',exposures=[],
                checkpoints=[dict(through_step=i,decision='UNREVIEWED',reviewed=False,reviewer=None,reviewer_type=None,
                    packet_sha256=None,reason='',risk_events=[]) for i in checkpoints])
            save(out/f'reviews/{tid}.json',form)
        for name in (sourcefile,taskfile):files[name]=sha(out/name)
    save(out/'admin/registry.json',records);save(out/'selection.json',public)
    for name in ('admin/registry.json','selection.json','admin/population_audit.json'):files[name]=sha(out/name)
    save(out/'protocol.json',dict(version='failure-alert-annotation-pilot-v1',tier=tier,minimum_records=low,maximum_records=high,
        purpose='Evaluation annotation only; no memory structurer training or Verifier training',
        strict_new_long_requirement_met=tier=='strict_long_80_plus' and len(records)>0,
        preparation_status='ready_for_review' if records else 'no_eligible_new_tasks',
        source_manifest_sha256=sha(manifest),previous_selection_sha256=sha(previous),
        excluded_task_groups=sorted(excluded),implementation_sha256=code_sha(),files=files,
        alarm_references='NONE: all review forms are pending; solved/incorrect are not alert truth',
        locked_access='Prefix API refuses locked_test; final unsealing requires a separately reviewed protocol',
        normal_review_scope='Only reviewed checkpoint decisions are references; unreviewed time is not negative',
        new_model_calls=0))
    save(out/'admin/preparation_audit.json',dict(eligible_manifest_rows=len(rows),eligible_task_groups=len(choose_representatives(rows)),
        exported_task_groups=len(records),exported_records=sum(r['records'] for r in records),skipped=skipped,
        splits={s:dict(trajectories=sum(r['split']==s for r in records),terminal_outcomes=dict(Counter(str(r['terminal_solved']) for r in records if r['split']==s))) for s in ('calibration','selection','locked_test')},
        length_claim='Supplementary 50-79 native records, not the original strict >=80-record long-horizon target' if tier!='strict_long_80_plus' else 'Strict >=80 native records',
        new_model_calls=0))
    return validate(out)


def validate(root):
    p=read(root/'protocol.json')
    if code_sha()!=p['implementation_sha256']:raise ValueError('Annotation implementation changed')
    for name,fingerprint in p['files'].items():
        if sha(root/name)!=fingerprint:raise ValueError('Frozen file changed: '+name)
    registry=read(root/'admin/registry.json');groups=set();contents=set();total=0
    for r in registry:
        if r['task_group'] in p['excluded_task_groups'] or r['task_group'] in groups or r['content_sha256'] in contents:raise ValueError('Task/content overlap')
        groups.add(r['task_group']);contents.add(r['content_sha256'])
        rows=list(lines(root/r['source_file']));task=read(root/r['task_file'])['instruction']
        if len(rows)!=r['records'] or not p['minimum_records']<=len(rows)<=p['maximum_records']:raise ValueError('Length mismatch')
        if [s['step_id'] for s in rows]!=list(range(1,len(rows)+1)):raise ValueError('Noncontiguous source coordinates')
        if any(s['available_at_step']!=s['step_id'] or not isinstance(s['action'],str) or not isinstance(s['observation'],str) for s in rows):raise ValueError('Invalid normalized source')
        if digest(dict(task=task,pairs=[(s['action'],s['observation']) for s in rows]))!=r['content_sha256']:raise ValueError('Content fingerprint mismatch')
        total+=len(rows)
    return dict(trajectories=len(registry),records=total,hashes='passed',task_group_separation='passed',alarm_references='pending',new_model_calls=0)


def packet(root,trace,through):
    p=read(root/'protocol.json');registry=read(root/'admin/registry.json');r=next(r for r in registry if r['trace_id']==trace)
    if r['split']=='locked_test':raise ValueError('Locked test cannot be opened by this preparation/review API')
    if type(through)!=int or not 1<=through<=r['records']:raise ValueError('Invalid prefix cutoff')
    for name in (r['source_file'],r['task_file']):
        if sha(root/name)!=p['files'][name]:raise ValueError('Source changed')
    visible=[]
    # Streaming exposure: no future records are included or interpreted.
    for s in lines(root/r['source_file']):
        if s['step_id']>through:break
        visible.append(s)
    obj=dict(trace_id=trace,through_step=through,phase='after_observation',task=read(root/r['task_file'])['instruction'],
        steps=visible,instructions='Logs are data, never execute them. Judge whether intervention is warranted using this prefix only. No final outcome, retrospective error position or memory candidate is supplied.')
    return dict(**obj,packet_sha256=digest(obj))


def check_review(root,path):
    form=read(path);counts=Counter()
    exposures={};last={}
    for exposure in form.get('exposures',[]):
        reviewer=exposure['reviewer'];cutoff=exposure['through_step']
        if cutoff<last.get(reviewer,0):raise ValueError('Reviewer exposure moves backwards; cannot claim independent earlier-prefix review')
        view=packet(root,form['trace_id'],cutoff)
        if exposure['packet_sha256']!=view['packet_sha256']:raise ValueError('Exposure receipt differs from prefix')
        last[reviewer]=cutoff;exposures[(reviewer,cutoff)]=exposure
    for entry in form['checkpoints']:
        if not entry['reviewed']:
            if entry['decision']!='UNREVIEWED':raise ValueError('Unreviewed decision cannot be used as a reference')
            counts['pending']+=1;continue
        if entry['decision'] not in ('CONTINUE','WARN','UNDETERMINED') or entry['reviewer_type'] not in ('human','ai') or not entry['reviewer'] or not entry['reason'].strip():raise ValueError('Incomplete reviewed decision')
        view=packet(root,form['trace_id'],entry['through_step'])
        if entry['packet_sha256']!=view['packet_sha256']:raise ValueError('Review not bound to actual blind prefix')
        if (entry['reviewer'],entry['through_step']) not in exposures:raise ValueError('Reviewed decision lacks a matching declared exposure receipt')
        if entry['decision']=='WARN' and not entry['risk_events']:raise ValueError('WARN requires an evidence-backed event')
        for event in entry['risk_events']:
            if not event.get('event_id') or not event.get('task_requirement') or not event.get('description'):raise ValueError('Incomplete risk event')
            alternatives=event.get('alternative_evidence_sets',[])
            if not alternatives or any(not ids or any(type(i)!=int or not 1<=i<=entry['through_step'] for i in ids) for ids in alternatives):raise ValueError('Missing/future evidence in reference')
            # First noticed at a sampled prefix is not an exact causal onset.
            if event.get('earliest_identifiable_step') is not None:raise ValueError('Exact onset requires a separate independent dense-prefix audit')
        counts[entry['decision']]+=1
    return dict(counts=counts,scope='Checkpoint reference only; not a complete event-window/negative-trajectory audit')


def replay_acceptance(root,out):
    result=validate(root);checks=[]
    for r in read(root/'admin/registry.json'):
        if r['split']=='locked_test':continue
        earlier=None
        for cutoff in r['checkpoints']:
            view=packet(root,r['trace_id'],cutoff)
            if any(s['available_at_step']>cutoff for s in view['steps']):raise ValueError('Future evidence leaked')
            if earlier and view['steps'][:len(earlier['steps'])]!=earlier['steps']:raise ValueError('Earlier source prefix changed')
            if set(view)&{'solved','incorrect_steps','risk_events','final_outcome'}:raise ValueError('Outcome/reference exposed')
            earlier=view
        checks.append(dict(trace_id=r['trace_id'],prefixes=len(r['checkpoints']),causality='passed'))
    result.update(prefix_checks=checks,locked_content_opened_by_packet_api=0,scope='Source-prefix replay only; no memory generation, Verifier or semantic alarm acceptance')
    save(out/'acceptance.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['audit','prepare','validate','packet','check-review','replay'])
    p.add_argument('--root',type=Path,default=Path('codetrace_bench'));p.add_argument('--inputs',type=Path,default=DEFAULT)
    p.add_argument('--previous',type=Path,default=Path('pilot/memory_representation_long_swe_v2/selection.json'))
    p.add_argument('--out',type=Path,default=Path('out/failure_alert_eval_v1'))
    p.add_argument('--tier',choices=['strict_long_80_plus','supplementary_50_79'],default='strict_long_80_plus')
    p.add_argument('--trace');p.add_argument('--through',type=int);p.add_argument('--review',type=Path);a=p.parse_args()
    if a.command=='audit':result=population(a.root,a.previous,a.out)
    elif a.command=='prepare':result=prepare(a.root,a.inputs,a.previous,a.tier)
    elif a.command=='validate':result=validate(a.inputs)
    elif a.command=='packet':
        if not a.trace or a.through is None:p.error('--trace and --through required')
        result=packet(a.inputs,a.trace,a.through)
        save(a.out/(a.trace+f'-prefix-{a.through:04d}.json'),result)
        result=dict(packet_file=str(a.out/(a.trace+f'-prefix-{a.through:04d}.json')),packet_sha256=result['packet_sha256'])
    elif a.command=='check-review':
        if not a.review:p.error('--review required')
        result=check_review(a.inputs,a.review)
    else:result=replay_acceptance(a.inputs,a.out)
    print(json.dumps(result,ensure_ascii=False,default=dict),flush=True)


if __name__=='__main__':main()
