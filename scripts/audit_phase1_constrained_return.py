"""Audit returned finite-readout receipts without any model generation."""
import argparse
from collections import Counter
from pathlib import Path
import statistics

from segmenter.constrained_memory_readout import SourceChoiceGrammar
from segmenter.phase1_7b_constrained import ROOT, validate, load_results, gate_status, report
from segmenter.phase1_7b_followup import assess, ARMS
from segmenter.phase1_memory_study import read, lines, sha
from segmenter.verifier_calibration import save, write_lines


def audit(returned,out,model_path):
    validate(ROOT); p=read(ROOT/'protocol.json'); source=Path(p['source'])
    identity=read(returned/'identity.json')
    if identity['protocol_sha256']!=sha(ROOT/'protocol.json') or identity['source_protocol_sha256']!=sha(source/'protocol.json'):
        raise ValueError('Returned protocol identity mismatch')
    baseline=read(source/'baseline_model.json')
    if any(identity['model'][key]!=baseline[key] for key in ('config_sha256','index_sha256','weight_files')):
        raise ValueError('Returned model identity differs from baseline')
    queries=list(lines(source/'requests.jsonl')); bykey={q['key']:q for q in queries}
    rows,done,cache=load_results(returned,queries)
    if len(done)!=240 or len(cache)!=166:raise ValueError('Incomplete conditions or unique prompts')
    gate=gate_status(queries,rows,p)
    if not gate['passed']:raise ValueError('Smoke gate failed')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
    grammars={}; original={}; seen_smoke=set(); smoke_hashes={bykey[k]['prompt_sha256'] for k in p['smoke_keys']}
    for r in rows:
        q=bykey[r['key']]; names=tuple(sorted(q['evidence_records']))
        if names not in grammars:grammars[names]=SourceChoiceGrammar(tokenizer,q['evidence_records'])
        grammar=grammars[names]
        if grammar.finish(r['generated_token_ids'])!=r['raw']:raise ValueError('Token IDs do not decode to exact legal JSON')
        if r.get('generation_error') or not r['grammar_verified'] or r['usage']['finish_reason']!='stop':raise ValueError('Runtime failure')
        if r['usage']['completion_tokens']!=len(r['generated_token_ids']):raise ValueError('Token accounting mismatch')
        if r['prompt_sha256'] in smoke_hashes:seen_smoke.add(r['prompt_sha256'])
        elif seen_smoke!=smoke_hashes:raise ValueError('Full inference began before all smoke outputs were present')
        if r['model_call_performed']:
            if r['prompt_sha256'] in original:raise ValueError('Repeated unique inference')
            original[r['prompt_sha256']]=r['key']
        elif r['reused_from']!=original.get(r['prompt_sha256']):raise ValueError('Cached source receipt mismatch')
    if len(original)!=166:raise ValueError('Model call accounting mismatch')
    pf=read(returned/'preflight.json')['checks']
    if len(pf)!=240 or {c['key'] for c in pf}!=set(bykey) or not all(c['fits'] for c in pf):raise ValueError('Incomplete preflight')
    refs={r['probe_id']:r for r in lines(source/'references.jsonl')}
    details=[]; groups={}
    for r in rows:
        q=bykey[r['key']]; ref=refs[q['probe_id']]; s=assess(r,q,ref)
        details.append(dict(key=r['key'],arm=q['arm'],probe_id=q['probe_id'],trace_id=q['trace_id'],probe_type=ref['probe_type'],
            claim=ref['claim'],expected=ref['answer'],required_steps=ref['required_steps'],**s))
    for arm in ARMS:
        subset=[r for r in details if r['arm']==arm]
        groups[arm]=dict(label_correct=sum(r['label_correct'] for r in subset),grounded_correct=sum(r['id_grounded'] for r in subset),
            correct_label_missing_required_source=sum(r['label_correct'] and not r['id_grounded'] for r in subset),
            predicted_labels=dict(Counter(r['decoded']['answer'] for r in subset)),
            selected_source_counts=dict(Counter(len(r['decoded']['steps']) for r in subset)),
            by_probe_type={kind:dict(n=sum(r['probe_type']==kind for r in subset),correct=sum(r['id_grounded'] for r in subset if r['probe_type']==kind)) for kind in sorted({r['probe_type'] for r in subset})})
    seconds=sorted(r['seconds'] for r in rows if r['model_call_performed'])
    write_lines(out/'results.jsonl',rows); report(ROOT,out)
    result=dict(protocol_identity='passed',model_identity_scope=identity['model']['integrity_scope'],token_language_validation='240/240 passed',
        smoke_precedes_full='passed',conditions=240,unique_model_calls=166,groups=groups,
        reference_labels=dict(Counter(r['answer'] for r in refs.values())),reference_scope='48 reused AI references, not human gold',
        observed_inference_seconds=dict(p50=statistics.median(seconds),p95=seconds[int(.95*(len(seconds)-1))],maximum=max(seconds),sum=sum(seconds)),
        timing_scope='Recorded generation calls only, excludes loading and preflight; not end-to-end live monitoring latency',
        returned_results_sha256=sha(returned/'results.jsonl'),new_model_calls=0)
    save(out/'return_audit.json',result);write_lines(out/'error_details.jsonl',(r for r in details if not r['id_grounded']))
    print(result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--returned',type=Path,default=Path('phase1_7b_constrained_v2'))
    parser.add_argument('--out',type=Path,default=Path('out/phase1_7b_constrained_v2_review'))
    parser.add_argument('--model-path',type=Path,required=True)
    args=parser.parse_args();audit(args.returned,args.out,args.model_path)
