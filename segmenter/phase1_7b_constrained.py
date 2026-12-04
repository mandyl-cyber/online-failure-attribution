"""V2: same frozen memory inputs, finite JSON decoding, gated eight-call smoke."""
import argparse
from collections import Counter
from pathlib import Path
import time

from segmenter.constrained_memory_readout import SourceChoiceGrammar
from segmenter.phase1_7b_followup import validate as validate_inputs, decode, report as base_report, dumps
from segmenter.phase1_memory_study import read, lines, sha, input_ids
from segmenter.verifier_calibration import save, normalized_sha, model_identity

ROOT = Path('pilot/phase1_7b_constrained_v2')
SOURCE = Path('pilot/phase1_7b_followup_v1')
DEFAULT_OUT = Path('out/phase1_7b_constrained_v2')


def implementation():
    return {name: normalized_sha(name) for name in (
        'segmenter/phase1_7b_constrained.py', 'segmenter/constrained_memory_readout.py',
        'segmenter/phase1_7b_followup.py', 'segmenter/action_effect_memory.py')}


def prepare(root, source):
    if root.exists():
        raise ValueError('Refusing to overwrite a frozen protocol')
    validate_inputs(source)
    queries = list(lines(source/'requests.jsonl'))
    # No references, labels or returned answers influence smoke selection.
    selected = {}; keys = []
    for arm in sorted({q['arm'] for q in queries}):
        for q in sorted((q for q in queries if q['arm'] == arm), key=lambda q: (-len(q['messages'][1]['content']), q['key'])):
            if q['prompt_sha256'] not in selected:
                selected[q['prompt_sha256']] = q; keys.append(q['key']); break
    for q in sorted(queries, key=lambda q: (-len(q['evidence_records']), -len(q['messages'][1]['content']), q['key'])):
        if len(keys) == 8: break
        if q['prompt_sha256'] not in selected:
            selected[q['prompt_sha256']] = q; keys.append(q['key'])
    if len(keys) != 8: raise ValueError('Expected eight distinct smoke prompts')
    save(root/'protocol.json', dict(version='7b-constrained-readout-v2', source=str(source).replace('\\','/'),
         source_protocol_sha256=sha(source/'protocol.json'), implementation=implementation(),
         smoke_keys=keys, smoke_gate='8/8 valid complete finite-language outputs; no semantic selection',
         max_new_tokens=96, grammar_source_cap=12, constrained_schema='answer enum + 1..3 sorted unique visible IDs, or UNKNOWN + []',
         comparison='Same 240 v1 requests, same prompts and facts; decoder changes only. No repaired v1 answers.',
         context_limit=8192))
    return validate(root)


def validate(root):
    p = read(root/'protocol.json'); source = Path(p['source'])
    if p['implementation'] != implementation(): raise ValueError('Constrained implementation drift')
    if sha(source/'protocol.json') != p['source_protocol_sha256']: raise ValueError('Source protocol drift')
    validate_inputs(source)
    qq = {q['key']: q for q in lines(source/'requests.jsonl')}
    smoke = [qq[key] for key in p['smoke_keys']]
    if len(smoke) != 8 or len({q['prompt_sha256'] for q in smoke}) != 8: raise ValueError('Invalid smoke selection')
    return dict(conditions=len(qq), unique_prompts=len({q['prompt_sha256'] for q in qq.values()}), smoke_calls=8, model_calls=0)


def preflight(args):
    validate(args.inputs)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    p = read(args.inputs/'protocol.json'); source = Path(p['source']); grammars = {}; checks = []
    for q in lines(source/'requests.jsonl'):
        names = tuple(sorted(q['evidence_records']))
        if names not in grammars: grammars[names] = SourceChoiceGrammar(tok, q['evidence_records'])
        grammar = grammars[names]
        n = len(input_ids(tok.apply_chat_template(q['messages'], tokenize=True, add_generation_prompt=True, return_dict=False)))
        checks.append(dict(key=q['key'], prompt_tokens=n, choices=len(grammar.candidates),
                           longest_output_tokens=grammar.max_tokens,
                           fits=n+p['max_new_tokens']<=p['context_limit'] and grammar.max_tokens<=p['max_new_tokens']))
    identity = dict(protocol_sha256=sha(args.inputs/'protocol.json'), source_protocol_sha256=sha(source/'protocol.json'),
                    model=dict(mode='tokenizer-only') if args.tokenizer_only else model_identity(args.model_path), decoder='finite-source-JSON-v2')
    if not args.tokenizer_only:
        old = read(source/'baseline_model.json')
        if any(identity['model'][k] != old[k] for k in ('config_sha256','index_sha256','weight_files')): raise ValueError('Model differs from frozen baseline')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'identity.json').exists() and read(args.out/'identity.json') != identity: raise ValueError('Resume identity drift')
    save(args.out/'identity.json', identity); save(args.out/'preflight.json', dict(checks=checks, model_calls=0))
    if not all(c['fits'] for c in checks): raise ValueError('Grammar/token budget does not fit; no truncation')
    print(dumps(dict(conditions=len(checks), grammar_round_trip='passed', longest_output_tokens=max(c['longest_output_tokens'] for c in checks), model_calls=0)), flush=True)
    return tok, p, grammars


def load_results(out, queries):
    rows = list(lines(out/'results.jsonl')) if (out/'results.jsonl').exists() else []
    expected = {q['key']:q for q in queries}; seen = set(); cache = {}
    for r in rows:
        if r['key'] in seen or r['key'] not in expected or r['prompt_sha256'] != expected[r['key']]['prompt_sha256'] or r.get('decoder') != 'finite-source-JSON-v2': raise ValueError('Returned result identity mismatch')
        seen.add(r['key']); cache.setdefault(r['prompt_sha256'], r)
        original = cache[r['prompt_sha256']]
        if any(r.get(k) != original.get(k) for k in ('raw','usage','generation_error')): raise ValueError('Deduplicated output changed')
    return rows, seen, cache


def gate_status(queries, rows, p):
    bykey = {q['key']:q for q in queries}; cache = {r['prompt_sha256']:r for r in rows}; checks = []
    for key in p['smoke_keys']:
        q = bykey[key]; r = cache.get(q['prompt_sha256']); error = None
        try:
            if not r or r.get('generation_error') or not r.get('grammar_verified') or r['usage'].get('finish_reason') != 'stop': raise ValueError('Missing/failed/incomplete constrained output')
            answer = decode(r['raw'],q)
            if not answer['exact_requested_schema']: raise ValueError('Extra fields')
            if answer['answer'] == 'UNKNOWN' and answer['steps']: raise ValueError('UNKNOWN must have empty evidence')
        except (ValueError, KeyError, TypeError) as exc: error = str(exc)
        checks.append(dict(key=key, passed=error is None, error=error))
    return dict(passed=all(c['passed'] for c in checks), checks=checks, criterion='Format and completion only, never answer accuracy')


def report(root, out):
    validate(root); p=read(root/'protocol.json'); source=Path(p['source'])
    queries=list(lines(source/'requests.jsonl')); rows, _, _=load_results(out,queries)
    result=base_report(source,out)
    result['constrained_readout']=dict(decoder='finite-source-JSON-v2',smoke_gate=gate_status(queries,rows,p),
        grammar_verified=sum(bool(r.get('grammar_verified')) for r in rows),
        failures=dict(Counter(r.get('error','valid') for r in rows)),
        caution='Grammar removes output-language failures; source selection and label correctness remain model predictions. Same reused development set, no alarm efficacy claim.')
    save(out/'summary.json',result)
    return result


def run(args):
    tok,p,grammars=preflight(args); queries=list(lines(Path(p['source'])/'requests.jsonl'))
    rows,done,cache=load_results(args.out,queries)
    smoke_hashes={q['prompt_sha256'] for q in queries if q['key'] in p['smoke_keys']}
    gate=gate_status(queries,rows,p)
    if args.command=='run' and not gate['passed']: raise ValueError('Full run blocked: run smoke first and inspect smoke_gate.json')
    targets=[q for q in queries if args.command=='run' or q['prompt_sha256'] in smoke_hashes]
    if all(q['key'] in done for q in targets):
        save(args.out/'smoke_gate.json',gate); report(args.inputs,args.out)
        if not gate['passed']: raise ValueError('Smoke failed; cached failures are not silently retried')
        return
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    model=AutoModelForCausalLM.from_pretrained(str(args.model_path),local_files_only=True,device_map='auto',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16)).eval()
    calls=0
    for q in targets:
        if q['key'] in done: continue
        reused=cache.get(q['prompt_sha256']); started=time.perf_counter(); raw=''; usage={}; error=None; verified=False; generated_ids=[]
        if reused:
            raw=reused['raw']; usage=reused['usage']; error=reused.get('generation_error'); verified=reused['grammar_verified']; generated_ids=reused['generated_token_ids']
        else:
            calls+=1
            try:
                grammar=grammars[tuple(sorted(q['evidence_records']))]
                inputs=tok.apply_chat_template(q['messages'],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to(model.device)
                length=inputs['input_ids'].shape[-1]
                with torch.inference_mode():
                    y=model.generate(**inputs,max_new_tokens=p['max_new_tokens'],do_sample=False,num_beams=1,
                        prefix_allowed_tokens_fn=grammar.callback(length),eos_token_id=tok.eos_token_id,pad_token_id=tok.eos_token_id,
                        forced_bos_token_id=None,forced_eos_token_id=None)
                generated_ids=y[0,length:].tolist(); raw=tok.decode(generated_ids,skip_special_tokens=True)
                if raw!=grammar.finish(generated_ids): raise ValueError('Generated text differs from exact allowed JSON')
                decode(raw,q); verified=True
                usage=dict(completion_tokens=len(generated_ids),finish_reason='stop')
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc); usage=dict(completion_tokens=len(generated_ids),finish_reason='error')
        r=dict(key=q['key'],prompt_sha256=q['prompt_sha256'],raw=raw,usage=usage,generation_error=error,
            generated_token_ids=generated_ids,grammar_verified=verified,decoder='finite-source-JSON-v2',
            model_call_performed=reused is None,reused_from=reused['key'] if reused else None,
            seconds=time.perf_counter()-started if reused is None else 0,status='valid' if verified and error is None else 'failed')
        if error:r['error']=error
        with (args.out/'results.jsonl').open('ab') as stream: stream.write((dumps(r)+'\n').encode())
        rows.append(r); done.add(q['key']); cache.setdefault(q['prompt_sha256'],r)
        print(dumps(dict(done=len(done),total=240,calls_this_invocation=calls,status=r['status'],cached=reused is not None)),flush=True)
        if error:
            break  # Preserve the failed receipt and stop spending GPU calls.
    gate=gate_status(queries,rows,p); save(args.out/'smoke_gate.json',gate)
    save(args.out/f'invocation_{time.time_ns()}.json',dict(command=args.command,calls=calls,gpu=torch.cuda.get_device_name(0)))
    report(args.inputs,args.out)
    if not gate['passed'] or any(r.get('generation_error') for r in rows): raise ValueError('Constrained runtime failed; inspect raw receipts before more calls')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','validate','preflight','smoke','run','report'])
    p.add_argument('--inputs',type=Path,default=ROOT);p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--out',type=Path,default=DEFAULT_OUT);p.add_argument('--model-path',type=Path)
    p.add_argument('--tokenizer-only',action='store_true');args=p.parse_args()
    if args.command=='prepare':print(dumps(prepare(args.inputs,args.source)))
    elif args.command=='validate':print(dumps(validate(args.inputs)))
    elif args.command=='report':report(args.inputs,args.out)
    else:
        if not args.model_path:p.error('--model-path required')
        if args.tokenizer_only and args.command!='preflight':p.error('Tokenizer-only cannot run inference')
        if args.command=='preflight':preflight(args)
        else:run(args)


if __name__=='__main__':main()
