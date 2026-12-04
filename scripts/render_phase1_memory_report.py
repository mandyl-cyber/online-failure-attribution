"""Render the deterministic Phase I JSON results as a readable technical report."""
import argparse
import json
from pathlib import Path


def render(out):
    report=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    text=['# Phase I memory study results','',report['scope'],'',
          'Primary scores are agreement with AI source-evidence references, not human alarm accuracy.',
          'Failures, missing outputs and UNKNOWN remain in the fixed denominator. Eight tasks are the analysis clusters.','',
          'Reference class counts: '+json.dumps(report['reference_class_counts'])+'.',
          f"Majority-label guess baseline (without grounding): {report['majority_label_guess_baseline']:.1%}.",'']
    for tag,model in report['models'].items():
        text.extend([f'## {tag}', '', 'Run status: '+model['run_status']+'.',''])
        if model['run_status']=='not_started':continue
        text.extend(['| Memory | Returned | Valid | UNKNOWN | Grounded exact | Label macro-F1 |',
                     '|---|---:|---:|---:|---:|---:|'])
        for arm,s in model['arms'].items():
            text.append(f"| {arm} | {s['returned']}/{s['expected']} | {s['valid']} | {s['unknown']} | {s['grounded_exact']:.1%} | {s['macro_label_f1']:.3f} |")
        for title in report['experiments']:
            text.extend(['',f'### {title}','',
                         '| Baseline | Candidate | Wins / losses / ties | Grounded delta | Task bootstrap 95% |',
                         '|---|---|---:|---:|---|'])
            for pair in model['paired']:
                if pair['experiment']!=title:continue
                lo,hi=pair['task_cluster_bootstrap_95']
                text.append(f"| {pair['baseline']} | {pair['candidate']} | {pair['wins']}/{pair['losses']}/{pair['ties']} | {pair['grounded_exact_delta']:+.1%} | [{lo:+.1%}, {hi:+.1%}] |")
        text.extend(['','Cross-unit association subset:',''])
        for arm in report['experiments']['3_association']:
            s=model['arms'][arm];value=s['cross_unit_grounded_exact']
            text.append(f"- {arm}: {value:.1%} on {s['cross_unit_relation_n']} probes." if value is not None else f'- {arm}: no eligible probes.')
    text.extend(['','## Interpretation limits','',
                 '- This is a reused eight-task development pilot. Intervals do not establish project-level generalization.',
                 '- AI references and link annotations are not independently human or prefix-blind audited.',
                 '- Literal quote validity and correct source IDs are necessary checks, not a full semantic entailment proof.',
                 '- Typed-link benefits combine relationship annotation with its serialization; they do not isolate graph layout alone.',
                 '- Alarm outputs are descriptive. No actionable-alarm precision/recall is computed without separate alarm references.',''])
    target=out/'report.md';target.write_text('\n'.join(text),encoding='utf-8')
    print(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=Path('out/phase1_memory_study_v1'))
    render(p.parse_args().out)
