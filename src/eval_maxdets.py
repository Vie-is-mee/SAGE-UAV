"""COCO bbox evaluation at a chosen number of detections per image (100 = COCO/MMDetection default, 500 = VisDrone
toolkit). Detections are first capped to the top-K by score *per image* (as MMDetection's max_per_img does), then
pycocotools COCOeval runs with maxDets=[1, 10, K]. Crowd boxes (VisDrone ignore/others, iscrowd=1) are handled by
COCOeval as usual: detections matched to them are neither TP nor FP.
"""
import argparse
import contextlib
import io
import json
from collections import defaultdict

NAMES = ['mAP', 'AP50', 'AP75', 'APs', 'APm', 'APl', 'AR1', 'AR10', 'ARmax', 'ARs', 'ARm', 'ARl']


def cap_per_image(dets, k):
    by = defaultdict(list)
    for d in dets:
        by[d['image_id']].append(d)
    out = []
    for v in by.values():
        out += sorted(v, key=lambda d: -d['score'])[:k]
    return out


def evaluate(ann_file, dets, k):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(ann_file)
        capped = cap_per_image(dets, k)
        if not capped:
            return {n: 0.0 for n in NAMES}
        dt = gt.loadRes(capped)
        ev = COCOeval(gt, dt, 'bbox')
        ev.params.maxDets = [1, 10, k]
        ev.evaluate(); ev.accumulate()
    # pycocotools' summarize() hard-codes maxDets=100 for the AP rows, so read the arrays directly.
    # precision: [T iou, R recall, K cls, A area, M maxDets]; recall: [T, K, A, M]; area order all/small/medium/large.
    import numpy as np
    P, R, iou = ev.eval['precision'], ev.eval['recall'], ev.params.iouThrs

    def ap(a, t=None):
        p = P[:, :, :, a, -1] if t is None else P[np.where(np.isclose(iou, t))[0], :, :, a, -1]
        p = p[p > -1]
        return float(p.mean()) if p.size else -1.0

    def ar(a, m=-1):
        r = R[:, :, a, m]
        r = r[r > -1]
        return float(r.mean()) if r.size else -1.0
    stats = [ap(0), ap(0, .5), ap(0, .75), ap(1), ap(2), ap(3), ar(0, 0), ar(0, 1), ar(0), ar(1), ar(2), ar(3)]
    return {n: round(v * 100, 2) for n, v in zip(NAMES, stats)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--dets', required=True)
    ap.add_argument('--k', default='100,500')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dets = json.loads(open(a.dets).read())
    res = {f'@{k}': evaluate(a.ann, dets, int(k)) for k in a.k.split(',')}
    open(a.out, 'w').write(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == '__main__':
    main()
