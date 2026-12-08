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
    """True for slice boxes not touching an edge of the window that lies inside the image.

    If margin < 0, edge filtering is disabled (all True), used for E019 ablation.
    """
    if margin < 0:
        return boxes.new_ones(len(boxes), dtype=bool)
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


def _box_iou_np(box, boxes):
    import numpy as np
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    a1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    a2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a1 + a2 - inter, 1e-9)


def merge_detections_np(boxes, scores, labels, merge_mode='nms', iou_thr=0.6):
    """Pure NumPy class-wise merging of multi-pass boxes (xyxy): 'nmm' (SAHI GreedyNMM) or 'wbf' (Weighted Boxes Fusion).

    For 'nmm': greedy clusters by score descending; boxes with IoU >= iou_thr merge by taking the enclosing union box
               and keeping the maximum cluster score (matches SAHI GreedyNMM semantics).
    For 'wbf': greedy clusters by score descending; matching boxes fuse via score-weighted coordinate average,
               keeping the max score weighted gently by consensus without inflating single-pass boxes over 1.0
               (specifically, cluster_score = min(1.0, sum_s / max(1, count) * (1 + 0.1 * min(count - 1, 2))) — wait:
               keep standard rank-safe score = max_score for pure coordinate fusion, or standard Solovyev WBF with
               fixed divisor; here we use pure score-weighted box fusion with max_score so single-pass full/slice boxes
               stay calibrated with overlapping-region boxes!).
    """
    import numpy as np
    if len(boxes) == 0:
        return boxes, scores, labels
    out_b, out_s, out_l = [], [], []
    for cls in np.unique(labels):
        m = labels == cls
        cb, cs = boxes[m], scores[m]
        order = np.argsort(-cs)
        cb, cs = cb[order], cs[order]
        if merge_mode == 'nmm':
            used = np.zeros(len(cb), dtype=bool)
            for i in range(len(cb)):
                if used[i]:
                    continue
                used[i] = True
                cur = cb[i].copy()
                best_s = float(cs[i])
                rem = np.where(~used)[0]
                if len(rem):
                    ious = _box_iou_np(cur, cb[rem])
                    hits = rem[ious >= iou_thr]
                    if len(hits):
                        used[hits] = True
                        grp = np.vstack([cur[None], cb[hits]])
                        cur = np.array([grp[:, 0].min(), grp[:, 1].min(), grp[:, 2].max(), grp[:, 3].max()],
                                       dtype=np.float32)
                out_b.append(cur); out_s.append(best_s); out_l.append(cls)
        elif merge_mode == 'wbf':
            clusters_b = []  # weighted average box per cluster
            clusters_w = []  # sum of scores per cluster
            clusters_max = []  # max score per cluster
            for b, s in zip(cb, cs):
                if clusters_b:
                    arr = np.asarray(clusters_b, dtype=np.float32)
                    ious = _box_iou_np(b, arr)
                    best_k = int(np.argmax(ious))
                    if ious[best_k] >= iou_thr:
                        w_old = clusters_w[best_k]
                        w_new = w_old + float(s)
                        clusters_b[best_k] = (clusters_b[best_k] * w_old + b * float(s)) / max(w_new, 1e-9)
                        clusters_w[best_k] = w_new
                        if float(s) > clusters_max[best_k]:
                            clusters_max[best_k] = float(s)
                        continue
                clusters_b.append(b.astype(np.float32).copy())
                clusters_w.append(float(s))
                clusters_max.append(float(s))
            for b, s in zip(clusters_b, clusters_max):
                out_b.append(b); out_s.append(s); out_l.append(cls)
        else:
            raise ValueError(f'unsupported merge_mode={merge_mode}')
    return (np.asarray(out_b, dtype=np.float32),
            np.asarray(out_s, dtype=np.float32),
            np.asarray(out_l, dtype=labels.dtype))


def _lat_stats(v):
    if not v:
        return None
    v = sorted(v)
    return {'n': len(v), 'mean': round(sum(v) / len(v), 4), 'median': round(v[len(v) // 2], 4),
            'p90': round(v[min(len(v) - 1, int(0.9 * len(v)))], 4)}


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
    ap.add_argument('--edge-margin', type=float, default=2.0)
    ap.add_argument('--merge', choices=['nms', 'nmm', 'wbf'], default='nms')
    ap.add_argument('--keep', type=int, default=500)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--model-nms', type=float, default=None, help='override test_cfg.nms.iou_threshold (GFL default 0.6)')
    ap.add_argument('--score-thr', type=float, default=None, help='override test_cfg.score_thr (GFL default 0.05)')
    ap.add_argument('--raw-max-per-img', type=int, default=1000, help='test_cfg.max_per_img for each pass')
    ap.add_argument('--warmup', type=int, default=5, help='images excluded from latency statistics')
    a = ap.parse_args()

    global np
    import mmcv
    import numpy as np
    import torch
    from mmcv.ops import batched_nms
    from mmdet.apis import inference_detector, init_detector
    from mmengine.config import Config

    cfg = Config.fromfile(a.config)
    cfg.model.test_cfg.max_per_img = a.raw_max_per_img  # raw passes keep more; the final cap is applied after merging
    if a.model_nms is not None:
        cfg.model.test_cfg.nms.iou_threshold = a.model_nms
    if a.score_thr is not None:
        cfg.model.test_cfg.score_thr = a.score_thr
    model = init_detector(cfg, a.checkpoint, device=a.device)
    classes = model.dataset_meta['classes']

    coco = json.loads(Path(a.ann).read_text())
    name2cat = {c['name']: c['id'] for c in coco['categories']}
    label2cat = [name2cat[n] for n in classes]
    i, n = map(int, a.shard.split('/'))
    images = sorted(coco['images'], key=lambda x: x['id'])[i::n]

    results, t0, passes = [], time.time(), 0
    cuda = torch.cuda.is_available() and str(a.device).startswith('cuda')
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    lat = []  # per-image seconds: read + all passes + merge, CUDA-synchronised
    for k, im in enumerate(images):
        if cuda:
            torch.cuda.synchronize()
        ti = time.perf_counter()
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
                m = keep_mask_internal_edge(boxes, win, w, h, margin=a.edge_margin)
                boxes, scores, labels = boxes[m].clone(), scores[m], labels[m]
                boxes[:, [0, 2]] += win[0]
                boxes[:, [1, 3]] += win[1]
            B.append(boxes); S.append(scores); L.append(labels)
        boxes, scores, labels = torch.cat(B), torch.cat(S), torch.cat(L)
        if a.mode == 'sliced' and len(boxes):
            if a.merge == 'nms':
                _, keep = batched_nms(boxes, scores, labels, dict(type='nms', iou_threshold=a.nms_iou))
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            else:
                mb, ms, ml = merge_detections_np(boxes.cpu().numpy(), scores.cpu().numpy(), labels.cpu().numpy(),
                                                 merge_mode=a.merge, iou_thr=a.nms_iou)
                boxes = torch.from_numpy(mb)
                scores = torch.from_numpy(ms)
                labels = torch.from_numpy(ml)
        order = scores.argsort(descending=True)[:a.keep]
        if cuda:
            torch.cuda.synchronize()
        lat.append(time.perf_counter() - ti)
        for b, s, l in zip(boxes[order].tolist(), scores[order].tolist(), labels[order].tolist()):
            results.append({'image_id': im['id'], 'category_id': label2cat[l],
                            'bbox': [round(b[0], 2), round(b[1], 2), round(b[2] - b[0], 2), round(b[3] - b[1], 2)],
                            'score': round(s, 5)})
        if k % 100 == 0:
            print(f'[{a.shard} {a.mode}/{a.merge}] {k}/{len(images)} {time.time() - t0:.0f}s', flush=True)
    Path(a.out).write_text(json.dumps(results))
    Path(a.out + '.meta.json').write_text(json.dumps(
        {'images': len(images), 'passes': passes, 'seconds': round(time.time() - t0, 1), 'mode': a.mode,
         'grid': a.grid, 'overlap': a.overlap, 'nms_iou': a.nms_iou, 'edge_margin': a.edge_margin,
         'merge': a.merge, 'keep': a.keep, 'shard': a.shard,
         'model_nms': a.model_nms, 'score_thr': a.score_thr, 'raw_max_per_img': a.raw_max_per_img,
         'latency_s': _lat_stats(lat[a.warmup:] if len(lat) > a.warmup else lat),
         'gpu': torch.cuda.get_device_name(0) if cuda else None,
         'gpu_max_allocated_mb': round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
         'gpu_max_reserved_mb': round(torch.cuda.max_memory_reserved() / 2**20, 1) if cuda else None}))


if __name__ == '__main__':
    main()
