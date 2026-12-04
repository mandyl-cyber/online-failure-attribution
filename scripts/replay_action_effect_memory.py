"""Exercise publication, active buffers and recovery on all real SWE records."""
import argparse
import hashlib
from pathlib import Path
import time

from segmenter.action_effect_memory import ActionEffectMemory
from segmenter.verifier_calibration import read,lines,save,write_lines


def replay(source,out,model_path):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
    results=[];views=[]
    for meta in read(source/'selection.json')['trajectories']:
        native=list(lines(source/meta['stream_file']));memory=ActionEffectMemory();start=1;sealed=0
        midpoint=len(native)//2
        if midpoint%8==0:midpoint+=1
        old=None;append_times=[]
        for s in native:
            now=time.perf_counter();memory.observe(s['step_id'],s['action'],s['observation']);append_times.append(time.perf_counter()-now)
            i=s['step_id']
            if i%8==0:
                evidence=[]
                for row in native[start-1:i]:
                    for field in ('action','observation'):
                        text=row[field];evidence.append(dict(source_step_id=row['step_id'],field=field,text=text,
                            availability_seq=row['step_id'],content_sha256=hashlib.sha256(text.encode()).hexdigest()))
                job=dict(stage=dict(start_step_id=start,end_step_id=i),detected_at_seq=i,evidence=evidence)
                memory.publish_stage_job(job);sealed+=1;start=i+1
            if i==midpoint:
                old=memory.view(i,tok);snapshot=memory.snapshot()
                state_path=out/meta['trace_id']/'checkpoint.json';memory.save(state_path)
                memory=ActionEffectMemory.restore(read(state_path))
                if memory.snapshot()!=snapshot or memory.view(i,tok,publication_revision=old['publication_revision'])!=old:raise ValueError('Checkpoint recovery mismatch')
            if i in (midpoint,len(native)):
                view=memory.view(i,tok);views.append(dict(trace_id=meta['trace_id'],**view))
                if any(n>=i for n in view['allowed_steps']):raise ValueError('Future/current evidence leaked')
        if memory.view(midpoint,tok,publication_revision=old['publication_revision'])!=old:raise ValueError('Later publications changed an earlier view')
        results.append(dict(trace_id=meta['trace_id'],records=len(native),sealed_stages=sealed,
                            active_tail_records=len(native)-(start-1),recovery='passed',future_publication_invariance='passed',
                            source_receipts=len(memory.steps),mean_observe_ms=1000*sum(append_times)/len(append_times)))
    write_lines(out/'views.jsonl',views)
    result=dict(traces=results,total_records=sum(r['records'] for r in results),model_calls=0,
                scope='Local extractive engineering replay; no semantic extraction quality or live alarm claim. Tail stays active; no invented EOF seal.')
    save(out/'acceptance.json',result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('pilot/memory_representation_long_swe_v2'))
    p.add_argument('--out',type=Path,default=Path('out/action_effect_memory_replay_v1'))
    p.add_argument('--model-path',type=Path,required=True)
    a=p.parse_args();replay(a.source,a.out,a.model_path)
