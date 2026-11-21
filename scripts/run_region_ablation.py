"""A1-0..A1-3 region-selection ablation on TRAIN-FIT labels (GEOMETRY evidence, not AP).

Output per method: selected_regions_<method>.json (input to the copy-paste/mosaic generator)
and one summary.json with coverage metrics. Budget default = 750 mosaics x 15 regions
(3x5 grid of 256 px regions = 768x1280, close to the 1333x800 training scale, so pasted
regions keep their native object scale).
"""
import argparse
import copy
import json
import sys
import time

import numpy as np
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.region_scfrs import METHODS, Params, class_rarity, fresh_copy, geometry_metrics, make_candidates, select_global  # noqa


def load(coco_path):
    d = json.loads(Path(coco_path).read_text(encoding='utf-8'))
    per = {im['id']: [] for im in d['images']}
    for a in d['annotations']:
        if not a.get('iscrowd'):
            per[a['image_id']].append(a)
    return d, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coco', required=True, help='instances_train_fit.json')
    ap.add_argument('--out', required=True)
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--budget', type=int, default=750 * 15)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--errors', default='', help='eada_errors.json (TRAIN-MONITOR) for method err')
    a = ap.parse_args()
    if any(k in Path(a.coco).name for k in ('val', 'test', 'monitor')):
        raise SystemExit('region selection may only read TRAIN-FIT labels')
    d, per = load(a.coco)
    p = Params(size=a.size)
    counts = Counter(x['category_id'] for anns in per.values() for x in anns)
    rarity = class_rarity(dict(counts), p.beta)
    t0 = time.time()
    base = []
    for im in d['images']:
        anns = per[im['id']]
        base.append(make_candidates(im['id'], [x['bbox'] for x in anns], [x['category_id'] for x in anns],
                                    im['width'], im['height'], p))
    build_s = round(time.time() - t0, 1)
    if 'err' in a.methods.split(','):
        if not a.errors:
            raise SystemExit('method err needs --errors (TRAIN-MONITOR error table)')
        from src.eada import cell_of
        er = json.loads(Path(a.errors).read_text(encoding='utf-8'))
        e = er['e_smoothed']
        for ic, im in zip(base, d['images']):
            ic.errw = np.array([e.get('%d_%d' % cell_of(x), er['e_bar']) for x in per[im['id']]], dtype=np.float64)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = {im['id']: im['file_name'] for im in d['images']}
    ann_ids = {im['id']: [x['id'] for x in per[im['id']]] for im in d['images']}
    summary = {'coco': str(a.coco), 'budget': a.budget, 'params': vars(p), 'rarity': rarity,
               'candidate_build_seconds': build_s, 'methods': {}}
    for m in a.methods.split(','):
        imgs = [fresh_copy(ic) for ic in base]
        t1 = time.time()
        picked = select_global(imgs, a.budget, m, p, rarity, a.seed)
        sel_s = round(time.time() - t1, 1)
        met = geometry_metrics(imgs, picked, p)
        met['select_seconds'] = sel_s
        summary['methods'][m] = met
        rows = []
        for rank, (i, j) in enumerate(picked):
            ic = imgs[i]
            x, y, s = (int(v) for v in ic.regions[j])
            inside = [ann_ids[ic.image_id][k] for k in range(len(ic.boxes)) if ic.inside[j][k]]
            rows.append(dict(rank=rank, image_id=ic.image_id, file_name=names[ic.image_id],
                             region_xywh=[x, y, s, s], ann_ids_inside=inside, cut_boxes=int(ic.cut[j]),
                             method=m))
        (out / f'selected_regions_{m}.json').write_text(json.dumps(rows), encoding='utf-8')
        print(m, json.dumps({k: v for k, v in met.items() if k != 'class_coverage'}), flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
