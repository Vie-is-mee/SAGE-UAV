"""E030: assemble reports/group/E030_uavgen_cost_compare.json from measured files.

Each --run is NAME=DIR, where DIR is <kernel output>/infer/<NAME>/val and holds, for MODE in (full, sliced):
  MODE.bbox.json              detections from src/sliced_infer.py with --model-nms 0.5 --score-thr 0.05
                              --raw-max-per-img 3000 --keep 3000 --nms-iou 0.5
  MODE.part{g}.json.meta.json per-GPU shard meta (latency_s, gpu, gpu_max_*_mb)
Scoring = paper protocol of UAVGen (App. A.3): score >= 0.05, <= 3000 boxes/image, pycocotools COCOeval default.
"""
import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

KEYS = ['mAP', 'AP50', 'AP75', 'APs', 'APm', 'APl']


def score(gt, path):
    by = defaultdict(list)
    for x in json.loads(Path(path).read_text()):
        if x['score'] >= 0.05:
            by[x['image_id']].append(x)
    dets = [y for v in by.values() for y in sorted(v, key=lambda z: -z['score'])[:3000]]
    n = [min(len(v), 3000) for v in by.values()]
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(dets), 'bbox')
        ev.evaluate(); ev.accumulate(); ev.summarize()
    boxes = {'images': len(by), 'max_per_image': max(n), 'mean_per_image': round(float(np.mean(n)), 1),
             'images_over_500': sum(k > 500 for k in n), 'images_at_3000': sum(k >= 3000 for k in n)}
    return dict(zip(KEYS, (round(100 * ev.stats[i], 2) for i in range(6)))), boxes


def cost(d, mode):
    metas = [json.loads(p.read_text()) for p in sorted(d.glob(f'{mode}.part*.json.meta.json'))]
    lat = [m['latency_s'] for m in metas]
    return {'gpu': sorted({m['gpu'] for m in metas}), 'shards': len(metas),
            'images': sum(m['images'] for m in metas),
            'shard_wall_s': [m['seconds'] for m in metas],
            'latency_median_s_per_image': [l['median'] for l in lat],
            'latency_mean_s_per_image': [l['mean'] for l in lat],
            'latency_p90_s_per_image': [l['p90'] for l in lat],
            'gpu_max_allocated_mb': max(m['gpu_max_allocated_mb'] for m in metas),
            'gpu_max_reserved_mb': max(m['gpu_max_reserved_mb'] for m in metas)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--run', action='append', required=True, help='NAME=DIR')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.ann)
    res = {}
    for r in a.run:
        name, d = r.split('=', 1)
        d = Path(d)
        res[name] = {}
        for mode in ('full', 'sliced'):
            m, b = score(gt, d / f'{mode}.bbox.json')
            res[name][mode] = {'metrics': m, 'boxes': b, 'cost': cost(d, mode)}
        print(name, {k: v['metrics'] for k, v in res[name].items()}, flush=True)
    Path(a.out).write_text(json.dumps({'protocol': 'VAL 548 images; NMS 0.5, score>=0.05, <=3000 boxes/image, '
                                       'COCOeval default (maxDets 100 per image-class)', 'runs': res},
                                      ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
