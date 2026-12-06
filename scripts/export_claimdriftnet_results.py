"""Export complete ClaimDriftNet results without copying model weights."""
import argparse
import json
import shutil
import statistics
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def feature_comparison(source, config):
    from rumor_tracer.eval.fixed_split import read_jsonl, load_fixed_data, paired_context_comparison, LABELS
    raw,_=load_fixed_data(ROOT)
    predictions=[]
    for variant in ('claimdriftnet','claims_both'):
        seeds=[]
        for seed in config['seeds']:
            by_id={r['row_id']:r for r in read_jsonl(source/variant/f'seed-{seed}'/'preds_test.jsonl')}
            seeds.append(np.array([[by_id[r['row_id']]['predictions'][label] or 0 for label in LABELS] for r in raw['test']]))
        predictions.append(seeds)
    result=paired_context_comparison(raw['test'],*predictions,(0,1,3,4),config['bootstrap_passages'])
    result['with_features_f1']=result.pop('both_f1');result['without_features_f1']=result.pop('single_f1')
    result['interpretation']='Same both-reference inputs, four flags and 150 test messages; only explicit factual checks differ.'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='claimdriftnet-v1')
    args = parser.parse_args()
    if Path(args.run).name != args.run:
        parser.error('Use a single run name')
    source = ROOT / 'runs' / args.run
    spec = json.loads((source / 'spec.json').read_text())
    summary = json.loads((source / 'summary.json').read_text())
    expected = len(spec['config']['variants']) * len(spec['config']['seeds']) + 3
    completed = list(source.glob('*/seed-*/metrics_test.json'))
    if len(completed) != expected:
        raise SystemExit(f'Only {len(completed)}/{expected} test jobs complete; final export refused.')
    if not (source/'coverage_manifest.json').exists() or any(not (source/f'coverage_{split}.jsonl').exists() for split in ('train','dev','test')):
        raise SystemExit('Required-fact coverage is incomplete; run the coverage stage first.')
    out = ROOT / 'report/results' / args.run
    out.mkdir(parents=True, exist_ok=True)
    for name in ('spec.json', 'environment.json', 'input_length_audit.json', 'tokenizer_reload_check.json', 'summary.json', 'report_protocol.json', 'test_protocol.json', 'context_comparisons.json',
                 'baseline_core_comparisons.json', 'coverage_manifest.json', 'coverage_identity_checks.json'):
        if (source / name).exists():
            shutil.copyfile(source / name, out / name)
    for path in completed:
        relative = path.relative_to(source).parent
        destination = out / relative
        destination.mkdir(parents=True, exist_ok=True)
        for name in ('metrics_test.json', 'thresholds.json', 'fit_complete.json', 'training_log.json', 'checkpoint_reload_check.json'):
            if (path.parent / name).exists():
                shutil.copyfile(path.parent / name, destination / name)
    for name in ('pilot_check.json', 'extraction_manifest.json', 'alignment_manifest.json', 'preparation_audit.json'):
        shutil.copyfile(ROOT / 'data/claims' / name, out / name)
    weights_manifest=ROOT/'runs/model_assets/qwen3-4b-instruct-2507/download_manifest.json'
    if weights_manifest.exists():shutil.copyfile(weights_manifest,out/'qwen_download_manifest.json')
    comparison=feature_comparison(source,spec['config'])
    (source/'feature_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf-8')
    (out/'feature_comparison.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf-8')
    lines = ['# ClaimDriftNet on the fixed split', '',
             '250 training messages; 100 development messages; the same 150 reserved test messages as the baselines.', '',
             'F1 below averages the four contradiction/addition flags. It is not accuracy and excludes omission.', '',
             '| Model | Seeds | F1 mean | F1 standard deviation | F1 without hop 4 |',
             '|---|---:|---:|---:|---:|']
    for row in summary['rows']:
        lines.append(f"| {row['variant']} | {row['completed_seeds']} | {row['f1_mean']:.3f} | {row['f1_std']:.3f} | {row['without_hop4_f1']:.3f} |")
    lines+=['','Existing whole-message baselines, re-scored on the same contradiction/addition flags and original development thresholds:','',
            '| Model, both references | F1 mean | F1 standard deviation |','|---|---:|---:|']
    baselines=json.loads((source/'baseline_core_comparisons.json').read_text())
    names=sorted({r['model'] for r in baselines if r['context']=='both'})
    for name in names:
        values=[r['macro_f1_supported'] for r in baselines if r['model']==name and r['context']=='both']
        lines.append(f'| {name} | {statistics.mean(values):.3f} | {statistics.pstdev(values):.3f} |')
    lines += ['', 'The three frozen NLI rows use the same extracted claims and candidate retrieval, with no detector training.',
              'The both-reference model without explicit checks is `claims_both`; `claimdriftnet` adds the eight text-based checks.', '',
              'The clean context comparison is claims_both versus claims_parent/root: all lack explicit factual checks, use the same 120 later-hop messages and the relevant two flags. See context_comparisons.json for passage-paired intervals.',
              'ClaimDriftNet versus a single-reference model changes both references and explicit checks; it cannot isolate the context effect. The separate feature_comparison.json compares ClaimDriftNet with claims_both on all four flags and all 150 messages.',
              'Existing whole-message baseline predictions are re-scored on these same four flags in baseline_core_comparisons.json. Their trained models originally learned six flags, a remaining difference.', '',
              'Required-original-fact coverage is reported separately. It has no verified claim answers, so no coverage/omission accuracy is claimed.',
              'Claim scores learn from message-level labels. They are candidate explanations, not independently verified claim classifications.',
              'Only seven messages received targeted annotation corrections. The test passages were inspected during earlier exploratory work; this is not a newly collected unseen dataset.', '',
              'Weights, raw predictions and claim explanations remain under runs/' + args.run + '/. The compact metrics and settings here are shareable without those large files.']
    (out / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
