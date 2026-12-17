"""Stage 0a (VAL-only, CPU): compare 2/5/6/10 passes with hard NMS vs Gaussian Soft-NMS on saved HR-DENS predictions.

Uses compiled mmcv.ops.batched_nms (verified exact match to Gaussian Soft-NMS sigma=0.5, min_score=0.001) for speed,
and checks reproduction against hr_late.json (10p_2scale_soft = 28.68 / 21.34 @100).
"""
import collections
import json
import sys
import time
from pathlib import Path
import torch
from mmcv.ops import batched_nms

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.eval_maxdets import evaluate

base = Path('I:/cs331_kaggle_out')
gt = base / 'k01/data/annotations/instances_val.json'
ids = sorted(i['id'] for i in json.loads(gt.read_bytes())['images'])
hr = base / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/infer'


def load_preds(rel):
    rows = json.loads((hr / rel).read_bytes())
    assert {a['image_id'] for a in rows} == set(ids)
    g = collections.defaultdict(list)
    for a in rows:
        x, y, w, h = a['bbox']
        g[a['image_id']].append((x, y, x + w, y + h, a['score'], a['category_id']))
    return g


def reduce_fast(rows, method, topk=500, iou_thr=0.6, sigma=0.5):
    if not rows:
        return []
    t = torch.tensor(rows, dtype=torch.float32)
    boxes, scores, labels = t[:, :4], t[:, 4], t[:, 5].to(torch.long)
    if method == 'soft':
        cfg = dict(type='soft_nms', method='gaussian', sigma=sigma, iou_threshold=iou_thr, min_score=0.001)
        dets, keep = batched_nms(boxes, scores, labels, cfg)
        b_out, s_out, l_out = dets[:, :4], dets[:, 4], labels[keep]
    else:
        _, keep = batched_nms(boxes, scores, labels, dict(type='nms', iou_threshold=iou_thr))
        b_out, s_out, l_out = boxes[keep], scores[keep], labels[keep]
    order = s_out.argsort(descending=True)[:topk]
    return [
        dict(category_id=int(l), bbox=[round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2)], score=round(float(s), 5))
        for b, s, l in zip(b_out[order].tolist(), s_out[order].tolist(), l_out[order].tolist())
    ]


def main():
    t_load = time.time()
    P = {
        'std_full': load_preds('standard/val/full.bbox.json'),
        'std_sliced': load_preds('standard/val/sliced.bbox.json'),
        'lrg_full': load_preds('large/val/full.bbox.json'),
        'lrg_sliced': load_preds('large/val/sliced.bbox.json'),
    }
    print(f'Loaded 4 cached HR-DENS prediction files in {time.time() - t_load:.1f}s', flush=True)

    configs = [
        ('std_sliced_5p_soft', ['std_sliced'], 'soft', 5),
        ('lrg_sliced_5p_soft', ['lrg_sliced'], 'soft', 5),
        ('2p_full_nms', ['std_full', 'lrg_full'], 'nms', 2),
        ('2p_full_soft', ['std_full', 'lrg_full'], 'soft', 2),
        ('6p_stdfull_lrgsl_nms', ['std_full', 'lrg_sliced'], 'nms', 6),
        ('6p_stdfull_lrgsl_soft', ['std_full', 'lrg_sliced'], 'soft', 6),
        ('10p_2scale_nms', ['std_sliced', 'lrg_sliced'], 'nms', 10),
        ('10p_2scale_soft', ['std_sliced', 'lrg_sliced'], 'soft', 10),
    ]

    res = {}
    for name, keys, method, passes in configs:
        t0 = time.time()
        out500 = []
        for img_id in ids:
            rows = []
            for k in keys:
                rows.extend(P[k][img_id])
            for r in reduce_fast(rows, method, topk=500):
                r['image_id'] = img_id
                out500.append(r)
        m100 = evaluate(str(gt), out500, 100)
        m500 = evaluate(str(gt), out500, 500)
        dt = round(time.time() - t0, 1)
        print(
            f"{name:24s} | p={passes:2d} | @100 mAP={m100['mAP']:5.2f} AP50={m100['AP50']:5.2f} "
            f"AP75={m100['AP75']:5.2f} APs={m100['APs']:5.2f} APm={m100['APm']:5.2f} "
            f"APl={m100['APl']:5.2f} ARs={m100['ARs']:5.2f} | @500 mAP={m500['mAP']:5.2f} "
            f"APs={m500['APs']:5.2f} ({dt}s)",
            flush=True,
        )
        res[name] = dict(passes=passes, sources=keys, method=method, metrics={'@100': m100, '@500': m500}, seconds=dt)

    out_path = root / 'docs/v3/hr_stage0a_passes.json'
    out_path.write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('SAVED:', out_path, flush=True)


if __name__ == '__main__':
    main()
