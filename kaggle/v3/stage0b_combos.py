"""Evaluate Stage 0b (inner Soft-NMS) 2/5/6/10-pass combinations + 4 size bins (<8, 8-16, 16-32, 32+) on VAL @100 and @500."""
import collections
import contextlib
import io
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from mmcv.ops import batched_nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.eval_maxdets import cap_per_image, evaluate

base = Path('I:/cs331_kaggle_out')
gt_path = base / 'k01/data/annotations/instances_val.json'
gt_coco = COCO(str(gt_path))
ids = sorted(gt_coco.getImgIds())
inner_dir = base / 'v3_stage0b_hr_inner'


def load_preds(rel):
    rows = json.loads((inner_dir / rel).read_bytes())
    assert {a['image_id'] for a in rows} == set(ids)
    g = collections.defaultdict(list)
    for a in rows:
        x, y, w, h = a['bbox']
        g[a['image_id']].append((x, y, x + w, y + h, a['score'], a['category_id']))
    return g


def merge_soft(rows, topk=500, sigma=0.5):
    t = torch.tensor(rows, dtype=torch.float32)
    cfg = dict(type='soft_nms', method='gaussian', sigma=sigma, iou_threshold=0.6, min_score=0.001)
    dets, keep = batched_nms(t[:, :4], t[:, 4], t[:, 5].to(torch.long), cfg)
    b_out, s_out, l_out = dets[:, :4], dets[:, 4], t[:, 5].to(torch.long)[keep]
    order = s_out.argsort(descending=True)[:topk]
    return [
        dict(
            category_id=int(l),
            bbox=[round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2)],
            score=round(float(s), 5),
        )
        for b, s, l in zip(b_out[order].tolist(), s_out[order].tolist(), l_out[order].tolist())
    ]


def eval_size_bins(dets, k=100):
    pred = cap_per_image(dets, k)
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt_coco, gt_coco.loadRes(pred), 'bbox')
        e.params.areaRng = [[0, 1e10], [0, 64 - 1e-6], [64, 256 - 1e-6], [256, 1024 - 1e-6], [1024, 1e10]]
        e.params.areaRngLbl = ['all', '<8', '8-16', '16-32', '32+']
        e.evaluate()
        e.accumulate()
    out = {}
    for i, lbl in enumerate(e.params.areaRngLbl):
        p = e.eval['precision'][:, :, :, i, -1]
        r = e.eval['recall'][0, :, i, -1]
        out[lbl] = {
            'AP': round(float(100 * p[p >= 0].mean()), 2),
            'macro_recall50': round(float(100 * r[r >= 0].mean()), 2),
            'classes': int((r >= 0).sum()),
        }
    return out


def main():
    P = {
        'std_full': load_preds('standard/val/full.bbox.json'),
        'std_ssoft': load_preds('standard/val/sliced_soft.bbox.json'),
        'lrg_full': load_preds('large/val/full.bbox.json'),
        'lrg_ssoft': load_preds('large/val/sliced_soft.bbox.json'),
    }

    combos = [
        ('inner_lrg_full_1p', ['lrg_full'], 1, False),
        ('inner_lrg_ssoft_5p', ['lrg_ssoft'], 5, False),
        ('inner_2p_full_soft', ['std_full', 'lrg_full'], 2, True),
        ('inner_6p_stdfull_lrgsl_soft', ['std_full', 'lrg_ssoft'], 6, True),
        ('inner_10p_2scale_soft', ['std_ssoft', 'lrg_ssoft'], 10, True),
    ]

    results = {}
    for name, keys, passes, do_merge in combos:
        t0 = time.time()
        dets = []
        if not do_merge:
            raw = json.loads((inner_dir / ({'lrg_full': 'large/val/full.bbox.json', 'lrg_ssoft': 'large/val/sliced_soft.bbox.json'}[keys[0]])).read_bytes())
            dets = raw
        else:
            for img_id in ids:
                rows = []
                for k in keys:
                    rows.extend(P[k][img_id])
                for r in merge_soft(rows, topk=500):
                    r['image_id'] = img_id
                    dets.append(r)
        m100 = evaluate(str(gt_path), dets, 100)
        bins = eval_size_bins(dets, 100)
        # only run @500 for merged combos (1p and 5p already have @500 in hr_stage0b_inner.json)
        m500 = evaluate(str(gt_path), dets, 500) if do_merge else None
        dt = round(time.time() - t0, 1)
        s500 = f"mAP={m500['mAP']:5.2f} APs={m500['APs']:5.2f}" if m500 else "(in stage0b)"
        print(
            f"{name:28s} | p={passes:2d} | @100 mAP={m100['mAP']:5.2f} AP50={m100['AP50']:5.2f} "
            f"AP75={m100['AP75']:5.2f} APs={m100['APs']:5.2f} APm={m100['APm']:5.2f} "
            f"APl={m100['APl']:5.2f} ARs={m100['ARs']:5.2f} | bins <8:{bins['<8']['AP']:4.2f} "
            f"8-16:{bins['8-16']['AP']:5.2f} 16-32:{bins['16-32']['AP']:5.2f} 32+:{bins['32+']['AP']:5.2f} | @500 {s500} ({dt}s)",
            flush=True,
        )
        results[name] = {
            'passes': passes,
            'sources': keys,
            'metrics': {'@100': m100, **({'@500': m500} if m500 else {})},
            'size_bins_100': bins,
            'seconds': dt,
        }

    out = root / 'docs/v3/hr_stage0b_combos.json'
    out.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('SAVED:', out, flush=True)


if __name__ == '__main__':
    main()
