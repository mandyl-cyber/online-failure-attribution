"""Correct quote validation against actual displayed records; never rerun a model.

Original responses, references, prompts, ID rules, quote lengths and output limits
remain unchanged. Results go to a separate scoring_v1_1 directory.
"""
import argparse
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path
import re

from segmenter.phase1_memory_study import validate,parse_answer,report,read,lines,sha,save,write_lines,norm
from scripts.render_phase1_memory_report import render


def displayed_records(memory):
    body=re.split(r'\n(?:OBJECT INDEX|TYPED EVIDENCE LINKS)',memory,maxsplit=1)[0]
    headers=list(re.finditer(r'^\[(STEP_\d+|GOAL_\d+)\]',body,re.M))
    records={}
    for index,header in enumerate(headers):
        if not header[1].startswith('STEP_'):continue
        end=headers[index+1].start() if index+1<len(headers) else len(body)
        span=re.split(r'\nMEMORY_UNIT_\d+\n',body[header.end():end],maxsplit=1)[0]
        if header[1] in records:raise ValueError('Duplicate displayed record header')
        records[header[1]]=span
    return records


def rescore(root,returned,out):
    validate(root);queries={q['key']:q for q in lines(root/'requests.jsonl')}
    references={r['probe_id']:r for r in lines(root/'references.jsonl')}
    checks={};stats=defaultdict(Counter);changes=[];hashes={}
    for tag in ('qwen7b','qwen32b'):
        folder=returned/tag;results=list(lines(folder/'results.jsonl'))
        hashes[tag]=sha(folder/'results.jsonl');identity=read(folder/'identity.json')
        checks[tag]=dict(protocol_match=identity['pack_sha256']==sha(root/'protocol.json'),
                         unique=len({r['key'] for r in results})==len(results),
                         complete={r['key'] for r in results}==set(queries),
                         prompt_match=all(r['prompt_sha256']==queries[r['key']]['prompt_sha256'] for r in results))
        if not all(checks[tag].values()):raise ValueError('Returned run identity/completeness failure: '+tag)
        output=[]
        for original in results:
            r=copy.deepcopy(original);q=queries[r['key']];s=stats[(tag,q['arm'])];s['n']+=1
            actual=displayed_records(q['memory'])
            if set(actual)!=set(q['evidence_records']):raise ValueError('Rendered header set differs from retained record set')
            s['original_valid']+=original['status']=='valid'
            s['original_grounded_correct']+=bool(original['status']=='valid' and original['answer']['answer']==references[q['probe_id']]['answer']
                 and set(references[q['probe_id']]['required_steps'])<={e['step_id'] for e in original['answer']['evidence']})
            try:
                obj=json.loads(re.sub(r'^```(?:json)?\s*|\s*```$','',r['raw'].strip()))
                if isinstance(obj,dict):
                    s['json_objects']+=1;s['raw_label_correct']+=obj.get('answer')==references[q['probe_id']]['answer']
            except (ValueError,TypeError):pass
            r['original_status']=original['status'];r['original_error']=original.get('error')
            r['scoring_version']='v1.1_actual_displayed_record_span'
            try:
                if r.get('usage',{}).get('finish_reason')=='length':raise ValueError('Output limit reached')
                answer=parse_answer(r['raw'],dict(q,evidence_records=actual))
                r.update(status='valid',answer=answer);r.pop('error',None)
            except (ValueError,TypeError,KeyError) as error:
                r.update(status='failed',error=type(error).__name__+': '+str(error));r.pop('answer',None)
            s['corrected_valid']+=r['status']=='valid'
            s['corrected_grounded_correct']+=bool(r['status']=='valid' and r['answer']['answer']==references[q['probe_id']]['answer']
                 and set(references[q['probe_id']]['required_steps'])<={e['step_id'] for e in r['answer']['evidence']})
            if r['status']!=original['status']:
                changes.append(dict(model=tag,key=r['key'],old_status=original['status'],new_status=r['status'],
                                    old_error=original.get('error'),new_error=r.get('error'),raw=r['raw']))
            output.append(r)
        write_lines(out/tag/'results.jsonl',output)
    result=report(root,out);render(out)
    note=('# Scoring correction v1.1\n\nThis is an offline re-score of unchanged model responses. '
          'The original validator joined canonical fields but omitted displayed field labels and separators. '
          'This rejected some literal quotes actually present in the displayed record. '
          'v1.1 validates the actual rendered STEP record, excluding other records, goals, indexes and links. '
          'No reference labels, ID whitelists, 8–240 character limits or output caps were relaxed. '
          'Original returned files remain unchanged.\n\n')
    (out/'report.md').write_text(note+(out/'report.md').read_text(encoding='utf-8'),encoding='utf-8')
    audit=dict(checks=checks,source_protocol_sha256=sha(root/'protocol.json'),original_results_sha256=hashes,
               rescued=sum(x['old_status']=='failed' and x['new_status']=='valid' for x in changes),
               newly_rejected=sum(x['old_status']=='valid' and x['new_status']=='failed' for x in changes),
               per_arm=[dict(model=k[0],arm=k[1],**v) for k,v in stats.items()],model_calls=0,
               interpretation='Raw-label agreement ignoring citation failures is diagnostic only. It does not replace grounded exact scoring.')
    save(out/'scorer_audit.json',audit);save(out/'scorer_changed_cases.json',changes)
    return result,audit


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=Path('pilot/phase1_memory_study_v1'))
    p.add_argument('--returned',type=Path,default=Path('phase1_memory_study_v1'))
    p.add_argument('--out',type=Path,default=Path('out/phase1_memory_study_v1_review/scoring_v1_1'))
    a=p.parse_args();_,audit=rescore(a.inputs,a.returned,a.out)
    print(json.dumps(dict(checks=audit['checks'],rescued=audit['rescued'],newly_rejected=audit['newly_rejected'])))
