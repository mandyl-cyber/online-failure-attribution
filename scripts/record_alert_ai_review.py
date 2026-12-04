"""Record an actually reviewed AI prefix judgment, preserving prior decisions.

This is a receipt writer, not an automatic label generator or human-gold claim.
"""
import argparse
from copy import deepcopy
from pathlib import Path

from segmenter.alert_annotation_pilot import read,save,packet,check_review


def record(root,trace,through,packet_sha,decision,reason,events=(),reviewer='codex-ai-prefix-v1',note=''):
    if decision not in ('CONTINUE','WARN','UNDETERMINED') or not reason.strip():raise ValueError('Explicit judgment and reason required')
    visible=packet(root,trace,through)
    if packet_sha!=visible['packet_sha256']:raise ValueError('Judgment is not bound to the viewed prefix')
    path=root/'ai_reviews'/f'{trace}.json'
    form=read(path) if path.exists() else read(root/'reviews'/f'{trace}.json')
    candidate=deepcopy(form)
    entry=next((r for r in candidate['checkpoints'] if r['through_step']==through),None)
    if entry is None:raise ValueError('Only predefined checkpoints may be recorded')
    if entry['reviewed']:raise ValueError('Previously reviewed judgment is immutable; create a separate adjudication version')
    prior=[e['through_step'] for e in candidate.get('exposures',[]) if e['reviewer']==reviewer]
    if prior and through<max(prior):raise ValueError('Cannot review an earlier prefix after later exposure')
    candidate.update(reference_type='single_ai_prefix_review_not_human_gold',independently_adjudicated=False)
    candidate.setdefault('exposures',[]).append(dict(reviewer=reviewer,through_step=through,packet_sha256=packet_sha,
        exposure_mode='prefix_only',note=note or 'Reviewer declares this judgment used only the visible prefix, not outcome/admin/future content.'))
    entry.update(decision=decision,reason=reason,reviewed=True,reviewer=reviewer,reviewer_type='ai',packet_sha256=packet_sha,risk_events=list(events))
    if note:entry['review_note']=note
    pending=path.with_suffix('.json.pending')
    save(pending,candidate)
    result=check_review(root,pending)
    pending.replace(path)
    return dict(review_file=str(path),**result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--trace',required=True);p.add_argument('--through',type=int,required=True)
    p.add_argument('--packet-sha',required=True);p.add_argument('--decision',choices=['CONTINUE','WARN','UNDETERMINED'],required=True)
    p.add_argument('--reason-file',type=Path,required=True);p.add_argument('--events-file',type=Path);p.add_argument('--reviewer',default='codex-ai-prefix-v1')
    a=p.parse_args();print(record(a.inputs,a.trace,a.through,a.packet_sha,a.decision,a.reason_file.read_text(encoding='utf-8'),read(a.events_file) if a.events_file else (),a.reviewer))
