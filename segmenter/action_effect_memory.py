"""Source-backed action/effect cards with stage publication and causal views.

This is an opt-in organizer/serializer, not a semantic claim extractor or a new
stage predictor. Stage jobs use the existing normalized evidence contract.
"""
from copy import deepcopy
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def encoded(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def digest(value):return hashlib.sha256(encoded(value)).hexdigest()
def sid(i):return f'STEP_{i:03d}'


def render_pairs(records,grouping='fixed',links=(),use_links=False):
    if grouping not in ('fixed','functional','subgoal','stage'):raise ValueError('Unknown grouping')
    groups=defaultdict(list)
    for record in records:groups[record[grouping]].append(record)
    blocks=[];spans={}
    for number,rows in enumerate(groups.values(),1):
        parts=[]
        for record in rows:
            fields=[('role',record['kind']),('summary',record['summary']),('attempt',record['action']),
                    ('observation',record['observation']),('objects',', '.join(record['objects']))]
            payload='\n'.join(f'{key}: {value}' for key,value in fields if value)
            parts.append(f"[{record['id']}] "+payload)
            if record['id'].startswith('STEP_'):
                if record['id'] in spans:raise ValueError('Duplicate source card')
                spans[record['id']]=payload
        blocks.append(f'MEMORY_UNIT_{number}\n'+'\n'.join(parts))
    text='\n\n'.join(blocks) or '[no retained history]'
    if use_links:
        byid={r['id']:r for r in records}
        selected=[{k:v for k,v in edge.items() if k!='cross_unit'} for edge in links
                  if edge['from'] in byid and edge['to'] in byid
                  and byid[edge['from']][grouping]!=byid[edge['to']][grouping]]
        if selected:text+='\nTYPED EVIDENCE LINKS (annotations, not causal proof)\n'+encoded(selected).decode()
    return text,spans


def citation_index(spans):
    return '\nALLOWED HISTORICAL STEP NUMBERS\n'+encoded(sorted(int(name.split('_')[1]) for name in spans)).decode()


def select_sources(numbers,spans):
    if not isinstance(numbers,list) or len(numbers)>3 or any(type(i)!=int for i in numbers) or len(set(numbers))!=len(numbers):
        raise ValueError('Expected at most three unique integer source IDs')
    if any(sid(i) not in spans for i in numbers):raise ValueError('Source ID is not visible in this memory view')
    return [dict(step_id=sid(i),displayed_record=spans[sid(i)],display_sha256=hashlib.sha256(spans[sid(i)].encode()).hexdigest()) for i in numbers]


def resolve_view_sources(view,numbers):
    selected=select_sources(numbers,view['evidence_records'])
    for source in selected:
        source['source_receipt']=deepcopy(view['source_receipts'][source['step_id']])
        source['view_sha256']=view['view_sha256'];source['publication_revision']=view['publication_revision']
    return selected


def excerpt(text,cap):
    if text is None:return '[missing field; not an observed empty result]'
    if len(text)<=cap:return text or '[observed empty field]'
    half=cap//2
    return text[:half]+'\n[explicit omission]\n'+text[-(cap-half):]


def cards_from_stage_job(job):
    stage=job['stage'];start=stage['start_step_id'];end=stage['end_step_id'];cutoff=job['detected_at_seq']
    if any(type(i)!=int for i in (start,end,cutoff)) or not 0<=start<=end<=cutoff:raise ValueError('Invalid normalized stage bounds')
    bystep=defaultdict(dict)
    for e in job['evidence']:
        i=e['source_step_id'];field=e['field'];text=e['text']
        if field not in ('action','observation') or type(i)!=int or not start<=i<=end or not isinstance(text,str):raise ValueError('Invalid source record')
        if type(e['availability_seq'])!=int or e['availability_seq']>cutoff:raise ValueError('Future evidence in stage job')
        if hashlib.sha256(text.encode()).hexdigest()!=e['content_sha256']:raise ValueError('Evidence content hash mismatch')
        if field in bystep[i]:raise ValueError('Ambiguous multiple records for one normalized step/field')
        bystep[i][field]=text
    return [dict(step_id=i,action=bystep[i].get('action'),observation=bystep[i].get('observation')) for i in range(start,end+1)]


class ActionEffectMemory:
    """Every observed record remains immutable; summaries publish only on sealing.

    Active stages retain extractive source cards. A later seal never changes what
    an earlier view could see. No success, recovery or dependency is inferred.
    """
    VERSION='action-effect-memory-v1'

    def __init__(self,start=1,fixed_span=8):
        if type(start)!=int or start<0 or type(fixed_span)!=int or fixed_span<1:raise ValueError('Invalid origin/span')
        self.start=start;self.fixed_span=fixed_span;self.steps={};self.stages=[];self.links=[];self._through=start-1;self.revision=0

    @property
    def observed_through(self):return self._through

    def observe(self,step_id,action,observation):
        if type(step_id)!=int or any(v is not None and not isinstance(v,str) for v in (action,observation)):raise ValueError('Invalid normalized source step')
        source=dict(step_id=step_id,action=action,observation=observation)
        source['sha256']=digest(source)
        if step_id in self.steps:
            if any(self.steps[step_id][k]!=v for k,v in source.items()):raise ValueError('Observed source changed')
            return False
        if step_id!=self.observed_through+1:raise ValueError('Noncontiguous normalized step')
        self.revision+=1;source['observed_revision']=self.revision
        self.steps[step_id]=source;self._through=step_id;return True

    def seal(self,start,end,published_at=None,selected_steps=None,goal=None):
        published_at=self.observed_through if published_at is None else published_at
        selected=list(range(start,end+1)) if selected_steps is None else list(selected_steps)
        if goal is not None and not isinstance(goal,str):raise ValueError('Goal must be optional unverified text')
        if any(type(i)!=int for i in (start,end,published_at)) or not self.start<=start<=end<=published_at<=self.observed_through:raise ValueError('Stage publication is not yet observable')
        if any(type(i)!=int or not start<=i<=end for i in selected) or len(set(selected))!=len(selected):raise ValueError('Invalid selected source records')
        candidate=dict(start=start,end=end,published_at=published_at,selected_steps=sorted(selected),goal=goal)
        for prior in self.stages:
            if prior['start']==start:
                same=all(prior[k]==candidate[k] for k in ('start','end','selected_steps','goal'))
                if same and published_at>=prior['published_at']:return False
                raise ValueError('Published stage changed or backdated')
        if published_at!=self.observed_through:raise ValueError('New stage publications cannot be backdated')
        expected=self.stages[-1]['end']+1 if self.stages else self.start
        if start!=expected:raise ValueError('Stages must seal contiguously')
        if self.stages and published_at<self.stages[-1]['published_at']:raise ValueError('Stage publication clock moved backwards')
        self.revision+=1;candidate['published_revision']=self.revision
        self.stages.append(candidate);return True

    def publish_stage_job(self,job,published_at=None,selected_steps=None):
        rows=cards_from_stage_job(job)
        for row in rows:
            source=self.steps.get(row['step_id'])
            if source is None or any(source[k]!=row[k] for k in ('action','observation')):raise ValueError('Stage job does not match observed source')
        when=self.observed_through if published_at is None else published_at
        if when<job['detected_at_seq']:raise ValueError('Cannot publish before seal detection')
        return self.seal(rows[0]['step_id'],rows[-1]['step_id'],when,selected_steps,job['stage'].get('goal'))

    def add_link(self,source,target,relation):
        if source not in self.steps or target not in self.steps or source>=target:raise ValueError('Link endpoints are not observed')
        if not isinstance(relation,str) or not relation or len(relation)>100:raise ValueError('Invalid relation annotation')
        edge=dict(**{'from':sid(source),'to':sid(target)},relation=relation,available_at_step=self.observed_through)
        if any(all(old[k]==edge[k] for k in ('from','to','relation')) for old in self.links):return False
        self.revision+=1;edge['published_revision']=self.revision;self.links.append(edge);return True

    def records_at(self,as_of_step,publication_revision=None):
        if type(as_of_step)!=int or not self.start<=as_of_step<=self.observed_through:raise ValueError('Unobserved assessment clock')
        revision=self.revision if publication_revision is None else publication_revision
        if type(revision)!=int or not 0<=revision<=self.revision or self.steps[as_of_step]['observed_revision']>revision:raise ValueError('Unobserved publication revision')
        visible=[(j,s) for j,s in enumerate(self.stages) if s['published_at']<=as_of_step and s['published_revision']<=revision]
        rows=[]
        for j,stage in visible:
            if stage['goal'] and stage['start']<as_of_step:
                i=stage['start'];rows.append(dict(id=f'GOAL_{i:03d}',step=i,available_at_step=stage['published_at'],kind='organizer_goal',
                    summary=stage['goal'],action='',observation='',objects=[],fixed=(i-self.start)//self.fixed_span,
                    stage=j,functional=(i-self.start)//self.fixed_span,subgoal=j))
        for i,source in sorted(self.steps.items()):
            if i>=as_of_step:continue
            stage=next(((j,s) for j,s in visible if s['start']<=i<=s['end']),None)
            if stage and i not in stage[1]['selected_steps']:continue
            stage_id=stage[0] if stage else len(visible)
            rows.append(dict(id=sid(i),step=i,available_at_step=stage[1]['published_at'] if stage else i,
                             kind='source_pair' if stage else 'active_unsealed_source_pair',
                             summary='Source excerpts only; no semantic success claim inferred.',
                             action=excerpt(source['action'],200),observation=excerpt(source['observation'],480),objects=[],
                             fixed=(i-self.start)//self.fixed_span,stage=stage_id,
                             functional=(i-self.start)//self.fixed_span,subgoal=stage_id,source_sha256=source['sha256']))
        return sorted(rows,key=lambda r:(r['step'],r['id']))

    def view(self,as_of_step,tokenizer,budget=3072,grouping='fixed',use_links=False,publication_revision=None):
        if type(budget)!=int or budget<1:raise ValueError('Invalid token budget')
        revision=self.revision if publication_revision is None else publication_revision
        records=self.records_at(as_of_step,revision);links=[e for e in self.links if e['available_at_step']<=as_of_step and e['published_revision']<=revision]
        kept=[]
        for record in reversed(records):
            trial=sorted([record]+kept,key=lambda r:r['step'])
            text,spans=render_pairs(trial,grouping,links,use_links);text+=citation_index(spans)
            if len(tokenizer.encode(text,add_special_tokens=False))<=budget:kept=trial
            else:break
        text,spans=render_pairs(kept,grouping,links,use_links);text+=citation_index(spans)
        tokens=len(tokenizer.encode(text,add_special_tokens=False))
        if tokens>budget:raise ValueError('Budget cannot fit even an empty view')
        return dict(as_of_step=as_of_step,publication_revision=revision,memory=text,evidence_records=spans,allowed_steps=[int(name.split('_')[1]) for name in spans],
                    memory_tokens=tokens,retained_ids=[r['id'] for r in kept],
                    source_receipts={r['id']:dict(source_step_id=r['step'],sha256=self.steps[r['step']]['sha256']) for r in kept if r['id'].startswith('STEP_')},
                    view_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    current_source=deepcopy(self.steps[as_of_step]))

    def snapshot(self):
        state=dict(version=self.VERSION,start=self.start,fixed_span=self.fixed_span,
                   steps=[self.steps[i] for i in sorted(self.steps)],stages=deepcopy(self.stages),links=deepcopy(self.links),revision=self.revision)
        return dict(state=state,sha256=digest(state))

    @classmethod
    def restore(cls,snapshot):
        state=snapshot['state']
        if snapshot['sha256']!=digest(state) or state['version']!=cls.VERSION:raise ValueError('Snapshot integrity/version failure')
        result=cls(state['start'],state['fixed_span'])
        events=[(s['observed_revision'],'observe',s) for s in state['steps']]
        events += [(s['published_revision'],'seal',s) for s in state['stages']]
        events += [(s['published_revision'],'link',s) for s in state['links']]
        events.sort(key=lambda e:e[0])
        if [e[0] for e in events]!=list(range(1,state['revision']+1)):raise ValueError('Invalid event revision sequence')
        for _,kind,value in events:
            if kind=='observe':
                check={k:value[k] for k in ('step_id','action','observation')}
                if digest(check)!=value['sha256']:raise ValueError('Source receipt changed')
                result.observe(value['step_id'],value['action'],value['observation'])
            elif kind=='seal':result.seal(value['start'],value['end'],value['published_at'],value['selected_steps'],value['goal'])
            else:
                if result.observed_through!=value['available_at_step']:raise ValueError('Invalid link availability clock')
                result.add_link(int(value['from'].split('_')[1]),int(value['to'].split('_')[1]),value['relation'])
        if result.snapshot()!=snapshot:raise ValueError('Snapshot does not reconstruct exactly')
        return result

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_name(path.name+'.pending');temporary.write_bytes(encoded(self.snapshot())+b'\n');temporary.replace(path)
