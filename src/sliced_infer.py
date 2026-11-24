"""Full-image and sliced (SAHI-style) inference for a trained MMDetection detector.

Akyon et al., "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection", ICIP 2022 (arXiv 2202.06934).
Inference only, no retraining. For each image:
  full   : one pass on the whole image (test pipeline resizes to 1333x800, as in training).
  sliced : full pass + a grid of overlapping slices (default 2x2, 20 % overlap). Each slice is resized by the same
           test pipeline, so a slice of ~0.56 W is up-sampled ~1.8x: tiny objects get more pixels on the FPN.
           Slice boxes touching an *internal* slice edge are dropped (truncated objects are better seen by the full
           pass or a neighbouring slice); the rest are shifted back and merged with the full-image boxes by
           class-wise NMS (IoU 0.6, same as the GFL test config), then the top `--keep` per image are kept.
Raw detections are written in COCO result format with up to `--keep` boxes per image; evaluation at 100 / 500
detections per image is done by src/eval_maxdets.py.

Runs inside the mmdet venv:  python -m src.sliced_infer --config C --checkpoint P --ann A --img-dir D --out O.json
  --mode full|sliced [--shard 0/2]
"""
import argparse
import json
import math
import time
from pathlib import Path


def slice_windows(w, h, grid=2, overlap=0.2):
    """Top-left aligned grid of `grid` x `grid` windows with the given fractional overlap, covering the image."""
    def axis(n):
        size = math.ceil(n / (grid - (grid - 1) * overlap))
        if grid == 1 or size >= n:
            return [(0, n)]
        starts = [round(i * (n - size) / (grid - 1)) for i in range(grid)]
        return [(s, s + size) for s in starts]
    return [(x0, y0, x1, y1) for (y0, y1) in axis(h) for (x0, x1) in axis(w)]


def keep_mask_internal_edge(boxes, win, w, h, margin=2.0):
    """True for slice boxes not touching an edge of the window that lies inside the image."""
    x0, y0, x1, y1 = win
    bx0, by0, bx1, by1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    bad = boxes.new_zeros(len(boxes), dtype=bool)
    if x0 > 0:
        bad |= bx0 <= margin
    if y0 > 0:
        bad |= by0 <= margin
    if x1 < w:
        bad |= bx1 >= (x1 - x0) - margin
    if y1 < h:
        bad |= by1 >= (y1 - y0) - margin
    return ~bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--ann', required=True)
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', choices=['full', 'sliced'], default='full')
    ap.add_argument('--grid', type=int, default=2)
    ap.add_argument('--overlap', type=float, default=0.2)
    ap.add_argument('--nms-iou', type=float, default=0.6)
    ap.add_argument('--keep', type=int, default=500)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()

    import mmcv
    import numpy as np
    import torch
    from mmcv.ops import batched_nms
    from mmdet.apis import inference_detector, init_detector
    from mmengine.config import Config

    cfg = Config.fromfile(a.config)
    cfg.model.test_cfg.max_per_img = 1000  # raw passes keep more; the final cap is applied after merging
    model = init_detector(cfg, a.checkpoint, device=a.device)
    classes = model.dataset_meta['classes']

    coco = json.loads(Path(a.ann).read_text())
    name2cat = {c['name']: c['id'] for c in coco['categories']}
    label2cat = [name2cat[n] for n in classes]
    i, n = map(int, a.shard.split('/'))
    images = sorted(coco['images'], key=lambda x: x['id'])[i::n]

    results, t0, passes = [], time.time(), 0
    for k, im in enumerate(images):
        img = mmcv.imread(str(Path(a.img_dir) / im['file_name']))
        h, w = img.shape[:2]
        crops, wins = [img], [None]
        if a.mode == 'sliced':
            for win in slice_windows(w, h, a.grid, a.overlap):
                crops.append(np.ascontiguousarray(img[win[1]:win[3], win[0]:win[2]]))
                wins.append(win)
        outs = inference_detector(model, crops)
        passes += len(crops)
        B, S, L = [], [], []
        for out, win in zip(outs, wins):
            p = out.pred_instances
            boxes, scores, labels = p.bboxes, p.scores, p.labels
            if win is not None and len(boxes):
                m = keep_mask_internal_edge(boxes, win, w, h)
                boxes, scores, labels = boxes[m].clone(), scores[m], labels[m]
                boxes[:, [0, 2]] += win[0]
                boxes[:, [1, 3]] += win[1]
            B.append(boxes); S.append(scores); L.append(labels)
        boxes, scores, labels = torch.cat(B), torch.cat(S), torch.cat(L)
        if a.mode == 'sliced' and len(boxes):
            _, keep = batched_nms(boxes, scores, labels, dict(type='nms', iou_threshold=a.nms_iou))
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        order = scores.argsort(descending=True)[:a.keep]
        for b, s, l in zip(boxes[order].tolist(), scores[order].tolist(), labels[order].tolist()):
            results.append({'image_id': im['id'], 'category_id': label2cat[l],
                            'bbox': [round(b[0], 2), round(b[1], 2), round(b[2] - b[0], 2), round(b[3] - b[1], 2)],
                            'score': round(s, 5)})
        if k % 100 == 0:
            print(f'[{a.shard} {a.mode}] {k}/{len(images)} {time.time() - t0:.0f}s', flush=True)
    Path(a.out).write_text(json.dumps(results))
    Path(a.out + '.meta.json').write_text(json.dumps(
        {'images': len(images), 'passes': passes, 'seconds': round(time.time() - t0, 1), 'mode': a.mode,
         'grid': a.grid, 'overlap': a.overlap, 'nms_iou': a.nms_iou, 'keep': a.keep, 'shard': a.shard}))


if __name__ == '__main__':
    main()
