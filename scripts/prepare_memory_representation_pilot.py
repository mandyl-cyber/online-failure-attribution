"""Export long, real SWE traces without invoking a language model or executing logs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded(value) + b'\n')


def archive_trajectory(path):
    import zstandard
    with path.open('rb') as file, zstandard.ZstdDecompressor().stream_reader(file) as stream:
        with tarfile.open(fileobj=stream, mode='r|') as archive:
            for member in archive:
                if member.isfile() and member.name.endswith('.traj'):
                    payload = archive.extractfile(member).read()
                    return json.loads(payload), member.name, hashlib.sha256(payload).hexdigest()
    raise ValueError('No native .traj in ' + str(path))


def extract(root, out, minimum=80):
    from segmenter.adapters.openhands import load_trajectory
    rows = [json.loads(line) for line in (root/'bench_manifest.verified.jsonl').read_text(encoding='utf-8').splitlines() if line]
    candidates = sorted([r for r in rows if str(r.get('source_relpath', '')).startswith('swe_raw/')
                         and r['step_count'] >= minimum], key=lambda r: (-r['step_count'], r['traj_id']))
    if out.exists():
        raise ValueError('Refusing to overwrite source export: ' + str(out))
    selection, private, failures = [], [], []
    for row in candidates:
        try:
            expected = row['step_count']
            if row['agent'] == 'SWE-agent':
                obj, member, fingerprint = archive_trajectory(root/row['artifact_path'])
                native = obj['trajectory']
                if len(native) != expected:
                    raise ValueError('Native step count differs from manifest')
                if any(not isinstance(s.get('action'), str) or not isinstance(s.get('observation'), str) for s in native):
                    raise ValueError('Native action/observation field absent or not text')
                task = next((m.get('content', '') for m in obj.get('history', []) if m.get('role') == 'user'), '')
                steps = [dict(step_id=i+1, action=str(s.get('action', '')),
                              observation=str(s.get('observation', '')),
                              exit_code=s.get('exit_code'), native_index=i)
                         for i, s in enumerate(native)]
                source = dict(kind='native_sweagent_trajectory', member=member, sha256=fingerprint,
                              archive=row['artifact_path'], normalization='one native trajectory entry per step; thought excluded')
            elif row['agent'] == 'OpenHands':
                native, meta = load_trajectory(root/row['source_relpath'], expect_steps=expected)
                count = meta.get('n_core', len(native))
                if count != expected:
                    raise ValueError(f'Converted {count}; expected {expected}')
                native = native[:expected]
                steps = [dict(step_id=i+1, action=s.action, observation=s.observation,
                              exit_code=s.exit_code, native_index=s.idx, tool=s.tool,
                              tool_class=s.tool_class, objects=s.touched_paths)
                         for i,s in enumerate(native)]
                task = meta.get('task', '')
                source_file = Path(meta.get('source', ''))
                source = dict(kind='completion_history_prefix_reconstruction', source=str(source_file),
                              sha256=hashlib.sha256(source_file.read_bytes()).hexdigest() if source_file.is_file() else None,
                              normalization='manifest-aligned tool calls; offline run selection only, never claimed as native live input')
            else:
                raise ValueError('Unsupported scaffold')
            if not isinstance(task, str) or not task.strip():
                raise ValueError('Initial user task unavailable')
            # Empty command output is an observed empty string, not a missing pair.
            # Empty native action entries remain explicit; never pad or fold them.
            tid = f'T{len(selection)+1:02d}'
            path = out/'sources'/f'{tid}.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b''.join(encoded(dict(s, available_at_step=s['step_id']))+b'\n' for s in steps))
            save(out/'tasks'/f'{tid}.json', dict(trace_id=tid, instruction=task, observed_at_step=0))
            item = dict(trace_id=tid, dataset='NJU-LINK/CodeTraceBench:verified', trajectory_id=row['traj_id'],
                        task_name=row['task_name'], agent=row['agent'], steps=len(steps), source=source,
                        stream_file=f'sources/{tid}.jsonl', stream_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        action_chars=sum(len(s['action']) for s in steps),
                        observation_chars=sum(len(s['observation']) for s in steps))
            item.update(nonempty_actions=sum(bool(s['action'].strip()) for s in steps),
                        empty_observations=sum(not bool(s['observation'].strip()) for s in steps))
            selection.append(item)
            starts = [s['start_step_id'] for s in row.get('stages', [])]
            base = min(starts) if starts else 1
            incorrect = sorted({int(i)-base+1 for stage in row.get('incorrect_stages', [])
                                for i in stage.get('incorrect_step_ids', [])})
            if any(not 1 <= i <= len(steps) for i in incorrect):
                raise ValueError('Incorrect-step coordinates do not align')
            private.append(dict(trace_id=tid, solved=row.get('solved'), incorrect_steps=incorrect,
                                annotation_base=base, source='existing retrospective dataset labels; not online alert truth'))
            print(json.dumps(dict(trace=tid, steps=len(steps), task=row['task_name'])), flush=True)
        except Exception as error:
            failures.append(dict(trajectory_id=row['traj_id'], error=type(error).__name__+': '+str(error)))
    save(out/'selection.json', dict(minimum_steps=minimum, filter='SWE source path, not category string; longest first, no error-position filtering',
                                   trajectories=selection, skipped=failures, step_count=sum(t['steps'] for t in selection),
                                   source_manifest_sha256=hashlib.sha256((root/'bench_manifest.verified.jsonl').read_bytes()).hexdigest(),
                                   scope='Long-tail project-seen exploratory pilot; not a randomly sampled deployment benchmark'))
    save(out/'scoring_only'/'retrospective_labels.json', private)


def outline(root, trace, start, end):
    rows = [json.loads(s) for s in (root/'sources'/f'{trace}.jsonl').read_text(encoding='utf-8').splitlines() if s]
    print(json.dumps(json.loads((root/'tasks'/f'{trace}.json').read_text(encoding='utf-8'))))
    for row in rows:
        if start <= row['step_id'] <= end:
            text = row['observation']
            print(json.dumps(dict(step=row['step_id'], action=row['action'][:900],
                                  observation_start=text[:700], observation_end=text[-500:] if len(text)>700 else '',
                                  action_chars=len(row['action']), observation_chars=len(text)), ensure_ascii=False))


def freeze_rendered(root, replay):
    """Export inspectable memory texts after tokenizer-only sequential replay."""
    from segmenter.memory_representation_pilot import validate, lines, read, MEMORY_ARMS, sha
    validate(root)
    info=read(replay/'preflight.json')
    identity=read(replay/'requests_identity.json')
    if identity['settings']['protocol']!=sha(root/'protocol.json'):
        raise ValueError('Replay belongs to another frozen protocol')
    if sha(replay/'requests.jsonl')!=identity['sha256']:
        raise ValueError('Request manifest changed')
    controlled={}; currents={}; output=[]
    for req in lines(replay/'requests.jsonl'):
        key=(req['trace_id'],req['step'],req['budget'])
        body=req['messages'][1]['content'].split('HISTORICAL MEMORY\n',1)[1]
        memory,sep,current=body.rpartition('\nCURRENT STEP\n')
        if not sep:raise ValueError('Malformed request')
        if key in currents and current!=currents[key]:raise ValueError('Current input differs across arms')
        currents[key]=current
        if req['arm'] in MEMORY_ARMS:
            if key in controlled and req['fact_ids']!=controlled[key]:raise ValueError('Controlled fact subset differs')
            controlled[key]=req['fact_ids']
        if any(i>=req['step'] for i in req['evidence_steps']):raise ValueError('Future history reference')
        if req['memory_tokens']>req['budget'] or not req['context_valid']:raise ValueError('Budget failure')
        output.append(dict(key=req['key'],trace_id=req['trace_id'],step=req['step'],arm=req['arm'],
                           budget=req['budget'],memory_text=memory,memory_tokens=req['memory_tokens'],
                           fact_ids=req['fact_ids'],evidence_steps=req['evidence_steps']))
    target=root/'organized_memories.jsonl'
    target.write_bytes(b''.join(encoded(row)+b'\n' for row in output))
    save(root/'local_acceptance.json',dict(info,controlled_fact_parity='passed',current_input_parity='passed',
                                         historical_reference_causality='passed',organized_memories_sha256=sha(target),
                                         tokenizer=identity['settings']['tokenizer'],remote_verifier_evaluation='not run',
                                         description='Prepared memory text, no task/current text duplication; tokenizer-only causal replay'))
    print(json.dumps(dict(memories=len(output),controlled_checkpoints=len(controlled),file=str(target))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['extract','outline','freeze-rendered'])
    p.add_argument('--root', type=Path, default=Path('codetrace_bench'))
    p.add_argument('--out', type=Path, default=Path('pilot/memory_representation_long_swe_v2'))
    p.add_argument('--trace', default='T01');p.add_argument('--start', type=int, default=1);p.add_argument('--end', type=int, default=16)
    p.add_argument('--minimum', type=int, default=80)
    p.add_argument('--replay-dir',type=Path,default=Path('out/memory_representation_long_swe_v2_final'))
    a=p.parse_args()
    if a.command=='extract':extract(a.root,a.out,a.minimum)
    elif a.command=='freeze-rendered':freeze_rendered(a.out,a.replay_dir)
    else:outline(a.out,a.trace,a.start,a.end)


if __name__=='__main__':main()
