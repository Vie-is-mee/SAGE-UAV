"""Validate TV1 COCO / B1 quality inputs and export an SN-SCS schedule.
The original measured mixing_v2.py is deliberately unchanged.
This adapter is not evidence of a new trained model.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from .mixing import quality_score
from .mixing_v2 import build_soft_coverage_schedule


def build_compatible_schedule(fit, original, provenance, quality, fixed, mode='soft_decay'):
    if fixed.get('mode') != 'fixed':
        raise ValueError('an explicit Fixed schedule is required')
    fit_names = {x['file_name']: str(x['id']) for x in fit['images']}
    fit_ids = set(fit_names.values())
    if len(fit_names) != len(fit['images']) or len(fit_ids) != len(fit_names):
        raise ValueError('duplicate FIT IDs or filenames')
    syn_ids = {str(x['id']) for x in original['images']}
    if len(syn_ids) != len(original['images']):
        raise ValueError('duplicate synthetic IDs')
    if set(map(str, quality['real_image_ids'])) != fit_ids:
        raise ValueError('quality manifest does not belong to this TRAIN-FIT')
    rows = list(quality.get('synthetic', [])) + list(quality.get('rejected', []))
    by_id = {str(x['image_id']): x for x in rows}
    if len(rows) != len(by_id) or set(by_id) != syn_ids:
        raise ValueError('quality rows must cover every original synthetic image exactly once')
    if len(provenance) != len(original['images']):
        raise ValueError('mosaic provenance length mismatch')
    for im, prov in zip(original['images'], provenance):
        if Path(prov['image_path']).name != Path(im['file_name']).name:
            raise ValueError('mosaic provenance filename mismatch')
        if not prov.get('sources') or any(s['file_name'] not in fit_names for s in prov['sources']):
            raise ValueError('source outside TRAIN-FIT')
        expected = {fit_names[s['file_name']] for s in prov['sources']}
        row = by_id[str(im['id'])]
        if row.get('origin') != 'synthetic' or row.get('source_split') != 'train_fit':
            raise ValueError('invalid quality provenance')
        if set(map(str, row['source_image_ids'])) != expected:
            raise ValueError('quality provenance does not match mosaic tile sources')
        if abs(quality_score(row) - float(row['quality_proxy'])) > 1e-7:
            raise ValueError('quality proxy mismatch')
    n_syn = 0
    steps = fixed['schedule']
    if len(steps) != fixed['epochs'] * fixed['steps_per_epoch'] or len(steps) != fixed['total_optimizer_steps']:
        raise ValueError('Fixed schedule length mismatch')
    for step in steps:
        if len(step['samples']) != fixed['batch_size']:
            raise ValueError('Fixed batch size mismatch')
        for sample in step['samples']:
            kind, iid = sample['kind'], str(sample['image_id'])
            if kind == 'real' and iid in fit_ids:
                continue
            if kind == 'synthetic' and iid in syn_ids:
                n_syn += 1
                continue
            raise ValueError('Fixed schedule references unknown sample')
    if n_syn != fixed['synthetic_sample_budget']:
        raise ValueError('Fixed budget mismatch')
    return build_soft_coverage_schedule(fixed, original, rows, mode=mode, seed=fixed['seed'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('fit-coco', 'original-coco', 'mosaic-manifest', 'quality-manifest', 'fixed-schedule', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--mode', choices=('soft_fixed', 'soft_decay'), default='soft_decay')
    args = p.parse_args()
    inputs = [Path(getattr(args, key)) for key in ('fit_coco', 'original_coco', 'mosaic_manifest', 'quality_manifest', 'fixed_schedule')]
    values = [json.loads(path.read_text(encoding='utf-8')) for path in inputs]
    result = build_compatible_schedule(*values, mode=args.mode)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    evidence = {'source_inputs': {str(path): digest(path) for path in inputs},
                'schedule_sha256': digest(dest), 'policy': result['policy'],
                'scope': 'TRAIN-FIT tile provenance; donor-level provenance is not independently tracked',
                'claim': 'schedule generation only, no new GPU metrics'}
    dest.with_suffix('.evidence.json').write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
