"""Size-gated merge of full-image and sliced detections (CPU, post-hoc).

Large boxes come from the full-image pass, small boxes from the sliced pass:
keep full boxes with sqrt(w*h) >= T and sliced boxes with sqrt(w*h) < T, then class-wise NMS and top-K per image.

Usage:
  python -m src.size_gated_merge --ann instances_val.json --full full.bbox.json --sliced sliced.bbox.json \
         --thr 32,64,96 --out gated.metrics.json
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def nms(boxes, scores, iou_thr):
    """Plain NMS on xywh boxes; returns kept indices sorted by score."""
    if len(boxes) == 0:
        return []
    b = np.asarray(boxes, dtype=np.float64)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = x1 + b[:, 2], y1 + b[:, 3]
    area = b[:, 2] * b[:, 3]
    order = np.argsort(-np.asarray(scores))
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def gate(full, sliced, thr, iou_thr=0.6, keep=500):
    size = lambda d: (d['bbox'][2] * d['bbox'][3]) ** 0.5
    groups = defaultdict(list)
    for d in full:
        if size(d) >= thr:
            groups[(d['image_id'], d['category_id'])].append(d)
    for d in sliced:
        if size(d) < thr:
            groups[(d['image_id'], d['category_id'])].append(d)
    per_img = defaultdict(list)
    for (img, _), ds in groups.items():
        k = nms([d['bbox'] for d in ds], [d['score'] for d in ds], iou_thr)
        per_img[img].extend(ds[i] for i in k)
    out = []
    for img, ds in per_img.items():
        out.extend(sorted(ds, key=lambda d: -d['score'])[:keep])
    return out


def main():
    from src.eval_maxdets import evaluate
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--full', required=True)
    ap.add_argument('--sliced', required=True)
    ap.add_argument('--thr', default='32')
    ap.add_argument('--k', default='100,500')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    full = json.load(open(a.full))
    sliced = json.load(open(a.sliced))
    res = {}
    for t in [float(x) for x in a.thr.split(',')]:
        dets = gate(full, sliced, t)
        res[f'T{t:g}'] = {f'@{k}': evaluate(a.ann, dets, int(k)) for k in a.k.split(',')}
        print(f'T={t:g}', {k: (v['mAP'], v['APs'], v['APm'], v['APl']) for k, v in res[f'T{t:g}'].items()}, flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
