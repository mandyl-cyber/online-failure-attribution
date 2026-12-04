"""Bounded successful-long source enrichment, not benign-label generation."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re
import urllib.request

from segmenter.alert_annotation_pilot import (read,lines,save,write_lines,sha,digest,
    task_group,allocate,code_sha,validate)
from scripts.prepare_external_swe_alert_source import normalize,REVISION,DATASET


def fetch_shard(cache,meta):
    if not re.fullmatch(r'data/train-\d{5}-of-\d{5}\.parquet',meta['path']):raise ValueError('Unexpected pinned shard path')
    if type(meta['size'])!=int or not 0<meta['size']<=100*1024*1024:raise ValueError('Shard exceeds download bound')
    if not re.fullmatch(r'[0-9a-f]{64}',meta['sha256']):raise ValueError('Invalid pinned digest')
    cache.mkdir(parents=True,exist_ok=True);path=cache/Path(meta['path']).name
    if not path.exists():
        temporary=path.with_suffix('.parquet.pending');count=0
        url=f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{meta["path"]}'
        with urllib.request.urlopen(url,timeout=45) as source,temporary.open('wb') as dest:
            while True:
                data=source.read(1024*1024)
                if not data:break
                count+=len(data)
                if count>meta['size']:raise ValueError('Downloaded bytes exceed pinned size')
                dest.write(data)
        if count!=meta['size'] or sha(temporary)!=meta['sha256']:raise ValueError('Pinned shard integrity failure')
        temporary.replace(path)
    if path.stat().st_size!=meta['size'] or sha(path)!=meta['sha256']:raise ValueError('Cached shard integrity failure')
    return path


def exclusion_set(manifest,packs):
    excluded={task_group(r['task_name']).casefold() for r in lines(manifest) if str(r.get('source_relpath','')).startswith('swe_raw/')}
    excluded.add('analogj__lexicon-336')
    for pack in packs:
        validate(pack)
        excluded.update(r['task_group'].casefold() for r in read(pack/'admin/registry.json'))
    return excluded


def prepare(cache,out,manifest,packs,target=24,max_shards=3):
    if out.exists():raise ValueError('Refusing to overwrite an enrichment pack')
    metadata_path=cache/'shard_manifest.json';metadata=read(metadata_path)
    if metadata['dataset']!=DATASET or metadata['revision']!=REVISION:raise ValueError('Pinned metadata revision mismatch')
    excluded=exclusion_set(manifest,packs);candidates={};snapshots=[];audits=[]
    import pyarrow.parquet as pq
    # First shard was already used in external-v1; never reselect its held-out tasks.
    for meta in sorted(metadata['shards'],key=lambda m:m['path'])[1:1+max_shards]:
        print('Fetching/verifying '+meta['path'],flush=True);path=fetch_shard(cache,meta)
        snapshots.append(dict(dataset=DATASET,revision=REVISION,**meta));counts=Counter();errors=Counter();index=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=['instance_id','model_name','target','trajectory','exit_status']):
            for row in batch.to_pylist():
                idx=index;index+=1;counts['rows_scanned']+=1
                if row['target'] is not True:counts['not_terminal_success']+=1;continue
                group=task_group(row['instance_id']).casefold()
                if group in excluded:counts['known_task_overlap']+=1;continue
                if group in candidates:counts['already_selected_group']+=1;continue
                if len(row['trajectory'])<162:counts['too_few_messages']+=1;continue
                try:task,steps,pending=normalize(row)
                except (ValueError,KeyError,TypeError) as exc:errors[str(exc)]+=1;continue
                if not 80<=len(steps)<=400:counts['pair_count_outside_80_400']+=1;continue
                fingerprint=digest(dict(task=task,pairs=[(s['action'],s['observation']) for s in steps]))
                item=dict(task_group=group,task_name=row['instance_id'],trajectory_id=meta['path']+':'+str(idx),
                    terminal_solved=True,records=len(steps),content_sha256=fingerprint,tail_pending=pending,
                    agent='SWE-agent (Nebius successful-long enrichment)',model=row['model_name'],row_index=idx,
                    raw_row_sha256=digest(row),source_shard=meta['path'],exit_status=row['exit_status'],
                    nonempty_actions=sum(bool(s['action'].strip()) for s in steps),observed_empty_outputs=sum(s['observation']=='' for s in steps),
                    provenance=dict(kind='pinned_native_message_pairs',dataset=DATASET,revision=REVISION,**meta,parquet_row=idx))
                candidates[group]=(item,task,steps);counts['new_successful_long_groups']+=1
        audits.append(dict(shard=meta['path'],counts=counts,rejected_normalization_reasons=errors))
        print(dict(shard=meta['path'],success_long_groups=len(candidates)),flush=True)
        if len(candidates)>=target:break
    ordered=sorted(candidates.values(),key=lambda x:hashlib.sha256(('success-enrichment-v1'+x[0]['task_group']).encode()).hexdigest())[:target]
    records=[];exports={};content_seen=set()
    for item,task,steps in ordered:
        if item['content_sha256'] in content_seen:continue
        content_seen.add(item['content_sha256']);tid=f'H{len(records)+1:03d}'
        records.append(dict(item,trace_id=tid));exports[tid]=(task,steps)
    splits=allocate(records,seed='success-enrichment-v1');files={};selection=[]
    for r in records:
        tid=r['trace_id'];r['split']=splits[tid];task,steps=exports[tid]
        base='locked_material' if r['split']=='locked_test' else 'review_material'
        r['source_file']=f'{base}/{tid}/steps.jsonl';r['task_file']=f'{base}/{tid}/task.json'
        r['checkpoints']=list(range(8,len(steps)+1,8))
        if r['checkpoints'][-1]!=len(steps):r['checkpoints'].append(len(steps))
        write_lines(out/r['source_file'],steps);save(out/r['task_file'],dict(instruction=task,observed_at_step=0))
        for name in (r['source_file'],r['task_file']):files[name]=sha(out/name)
        selection.append({k:r[k] for k in ('trace_id','split','records','checkpoints')})
        if r['split']!='locked_test':save(out/f'reviews/{tid}.json',dict(trace_id=tid,split=r['split'],reference_type='unreviewed_template_not_gold',exposures=[],
            checkpoints=[dict(through_step=i,decision='UNREVIEWED',reviewed=False,reviewer=None,reviewer_type=None,packet_sha256=None,reason='',risk_events=[]) for i in r['checkpoints']]))
    save(out/'admin/registry.json',records);save(out/'selection.json',selection);save(out/'admin/source_snapshots.json',snapshots)
    audit=dict(shard_audits=audits,download_bytes=sum(s['size'] for s in snapshots),eligible_unique_success_long_groups=len(candidates),
        exported_task_groups=len(records),exported_records=sum(r['records'] for r in records),target_groups=target,
        target_met=len(records)>=target,min_pairs=min((r['records'] for r in records),default=None),max_pairs=max((r['records'] for r in records),default=None),
        splits=dict(Counter(r['split'] for r in records)),new_verifier_calls=0,
        label_warning='Terminal success enrichment only. No prefix or whole trajectory has been certified benign.',
        sampling='At most three additional fixed shards; outcome-enriched task-ID-disjoint cohort; not deployment prevalence')
    save(out/'admin/source_audit.json',audit)
    for name in ('admin/registry.json','selection.json','admin/source_snapshots.json','admin/source_audit.json'):files[name]=sha(out/name)
    save(out/'protocol.json',dict(version='successful-long-source-enrichment-v1',tier='success_enriched_complete_pairs_80_400',minimum_records=80,maximum_records=400,
        excluded_task_groups=sorted(excluded),files=files,implementation_sha256=code_sha(),
        importer_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        normalizer_sha256=hashlib.sha256(Path('scripts/prepare_external_swe_alert_source.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        source_metadata_sha256=sha(metadata_path),source_revision=REVISION,alarm_references='NONE: pending review, not negative gold',
        known_manifest_sha256=sha(manifest),excluded_pack_protocols={str(p).replace('\\','/'):sha(p/'protocol.json') for p in packs},new_verifier_calls=0))
    print(audit);print(validate(out));return audit


def audit_export(cache,out):
    validate(out);registry=read(out/'admin/registry.json');snapshots=read(out/'admin/source_snapshots.json')
    import pyarrow.parquet as pq
    checked=0
    for meta in snapshots:
        path=fetch_shard(cache,meta);expected={r['row_index']:r for r in registry if r['source_shard']==meta['path']};offset=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32,columns=['instance_id','model_name','target','trajectory','exit_status']):
            for row in batch.to_pylist():
                i=offset;offset+=1
                if i not in expected:continue
                r=expected[i];task,steps,pending=normalize(row)
                if row['target'] is not True or digest(row)!=r['raw_row_sha256'] or task!=read(out/r['task_file'])['instruction'] or steps!=list(lines(out/r['source_file'])) or pending!=r['tail_pending']:
                    raise ValueError('Export does not match pinned source row')
                checked+=1
    if checked!=len(registry):raise ValueError('Missing source row')
    result=dict(native_round_trip_trajectories=checked,source_shards=len(snapshots),new_verifier_calls=0)
    save(cache/'export_round_trip.json',result);print(result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('out/nebius_success_enrichment_v1'))
    p.add_argument('--out',type=Path,default=Path('pilot/failure_alert_eval_success_v1'))
    p.add_argument('--manifest',type=Path,default=Path('codetrace_bench/bench_manifest.full.jsonl'))
    p.add_argument('--exclude-pack',action='append',type=Path)
    p.add_argument('--target',type=int,default=24);p.add_argument('--max-shards',type=int,default=3);p.add_argument('--audit-only',action='store_true')
    a=p.parse_args()
    if a.target<3 or not 1<=a.max_shards<=3:p.error('Target >=3 and max-shards in 1..3 required')
    packs=a.exclude_pack or [Path('pilot/failure_alert_eval_external_v1'),Path('pilot/failure_alert_eval_supplement_v1')]
    if a.audit_only:audit_export(a.cache,a.out)
    else:prepare(a.cache,a.out,a.manifest,packs,a.target,a.max_shards)
