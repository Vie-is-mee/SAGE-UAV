"""Stage 2 comprehensive CPU analysis (RAM-safe, cached, zero hardcoded numbers):
1. Complete 2x2 causal matrix (HR-DENS, B2 DGQP-only, B1 CARAFE-only, E197 CARAFE+DGQP)
   + A1 MS-only + E196 SNIP-MS on VAL (548 images, @100).
2. 4 size bins (<8, 8-16, 16-32, 32+) + per-class AP (10 VisDrone classes) in ONE COCOeval pass per file.
3. Exact paired bootstrap (B=1000, seed=2026):
   - Image-level resampling (N=548 images)
   - Video-sequence cluster resampling (K=76 drone flight sequences)
   Verified against COCOeval to < 0.015 on w=ones.
4. 10-pass Hard/Hard/Soft merge (standard/sliced + large/sliced -> outer Soft-NMS) for B1 CARAFE-only & B2 DGQP-only,
   run sequentially AFTER worker pools close to keep RAM usage minimal.
5. Exact training convergence curves from MMDetection vis_data/scalars.json.
"""
import collections
import concurrent.futures
import contextlib
import gc
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval_maxdets import cap_per_image, evaluate

BASE = Path('I:/cs331_kaggle_out')
GT_PATH = BASE / 'k01/data/annotations/instances_val.json'
CACHE_DIR = BASE / 'v3_stage2_cache'
OUT_PATH = ROOT / 'docs/v3/stage2_analysis.json'

MODELS = {
    'hr_dens': {
        'label': 'HR-DENS (0,0)',
        'hard': str(BASE / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'v3_stage0b_hr_inner/large/val/sliced_soft.bbox.json'),
        'std_hard': str(BASE / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/runs/DENS/work'),
    },
    'b2_dgqp': {
        'label': 'B2 DGQP-only (0,1)',
        'hard': str(BASE / 'trichh/cs331-v3-tv1-dgqp-hr-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'trichh/cs331-v3-tv1-dgqp-hr-2026/v1/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'trichh/cs331-v3-tv1-dgqp-hr-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'trichh/cs331-v3-tv1-dgqp-hr-2026/v1/runs/DENS/work'),
    },
    'b1_carafe': {
        'label': 'B1 CARAFE-only (1,0)',
        'hard': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/runs/DENS/work'),
    },
    'e197_carafe_dgqp': {
        'label': 'E197 CARAFE+DGQP (1,1)',
        'hard': str(BASE / 'namle90/cs331-v3-tv1-carafegfl2-hr-2026/v2/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'namle90/cs331-v3-tv1-carafegfl2-hr-2026/v2/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'namle90/cs331-v3-tv1-carafegfl2-hr-2026/v2/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'namle90/cs331-v3-tv1-carafegfl2-hr-2026/v2/runs/DENS/work'),
    },
    'a1_ms': {
        'label': 'A1 MS-only',
        'hard': str(BASE / 'namle90/cs331-v3-tv1-ms-hr-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'namle90/cs331-v3-tv1-ms-hr-2026/v1/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'namle90/cs331-v3-tv1-ms-hr-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'namle90/cs331-v3-tv1-ms-hr-2026/v1/runs/DENS/work'),
    },
    'e196_snip_ms': {
        'label': 'E196 SNIP-MS',
        'hard': str(BASE / 'khiemvn/cs331-v3-tv1-snipms-hr-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'khiemvn/cs331-v3-tv1-snipms-hr-2026/v1/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'khiemvn/cs331-v3-tv1-snipms-hr-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'khiemvn/cs331-v3-tv1-snipms-hr-2026/v1/runs/DENS/work'),
    },
}

AREA_RNG = [
    [0, 1e10],          # 0: all
    [0, 1024],          # 1: small (COCO <32^2)
    [1024, 9216],       # 2: medium (32^2..96^2)
    [9216, 1e10],       # 3: large (>=96^2)
    [0, 64 - 1e-6],     # 4: <8
    [64, 256 - 1e-6],   # 5: 8-16
    [256, 1024 - 1e-6], # 6: 16-32
    [1024, 1e10],       # 7: 32+
]
AREA_LBL = ['all', 'small', 'medium', 'large', '<8', '8-16', '16-32', '32+']
REC_THRS = np.linspace(0.0, 1.0, 101, endpoint=True)


def weighted_coco_metrics(cache: dict, w: np.ndarray, K: int = 10, T: int = 10):
    ap_tka = np.full((T, K, 4), -1.0, dtype=np.float64)
    eps = np.spacing(1)
    for ki in range(K):
        for ai in range(4):
            gt_counts, img_arr, tp_arr, fp_arr = cache[(ki, ai)]
            npig = int(np.dot(w, gt_counts))
            if npig == 0:
                continue
            if img_arr.size == 0:
                ap_tka[:, ki, ai] = 0.0
                continue
            dw = w[img_arr]
            nz = dw > 0
            if not np.any(nz):
                ap_tka[:, ki, ai] = 0.0
                continue
            dw_nz = dw[nz].astype(np.float64)
            tp = tp_arr[:, nz] * dw_nz[None, :]
            fp = fp_arr[:, nz] * dw_nz[None, :]
            tp_sum = np.cumsum(tp, axis=1)
            fp_sum = np.cumsum(fp, axis=1)
            rc = tp_sum / npig
            pr = tp_sum / (tp_sum + fp_sum + eps)
            pr_env = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
            for ti in range(T):
                inds = np.searchsorted(rc[ti], REC_THRS, side='left')
                valid = inds < pr_env.shape[1]
                q = np.zeros(101, dtype=np.float64)
                q[valid] = pr_env[ti, inds[valid]]
                ap_tka[ti, ki, ai] = q.mean()

    def mv(arr):
        v = arr[arr > -1]
        return float(100.0 * v.mean()) if v.size > 0 else float('nan')

    return np.array([
        mv(ap_tka[:, :, 0]),
        mv(ap_tka[0, :, 0]),
        mv(ap_tka[5, :, 0]),
        mv(ap_tka[:, :, 1]),
        mv(ap_tka[:, :, 2]),
        mv(ap_tka[:, :, 3]),
    ], dtype=np.float64)


def eval_one_file(args):
    key, mode, path_str, k = args
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfile = CACHE_DIR / f'{key}_{mode}_k{k}.pkl'
    t0 = time.time()
    if cfile.exists():
        with cfile.open('rb') as f:
            stats, bins, per_class, cache = pickle.load(f)
        return key, mode, stats, bins, per_class, cache, round(time.time() - t0, 1)

    with contextlib.redirect_stdout(io.StringIO()):
        gt_coco = COCO(str(GT_PATH))
    ids = sorted(gt_coco.getImgIds())
    dets = json.loads(Path(path_str).read_bytes())
    assert {r['image_id'] for r in dets} == set(ids), f'{path_str}: image_id mismatch'
    pred = cap_per_image(dets, k)
    del dets

    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt_coco, gt_coco.loadRes(pred), 'bbox')
        e.params.areaRng = AREA_RNG
        e.params.areaRngLbl = AREA_LBL
        e.params.maxDets = [k]
        e.evaluate()
        e.accumulate()

    P = e.eval['precision']
    R = e.eval['recall']

    def ap(ai, ti=None):
        arr = P[:, :, :, ai, 0] if ti is None else P[ti, :, :, ai, 0]
        v = arr[arr > -1]
        return round(float(100.0 * v.mean()), 2) if v.size else -1.0

    stats = {
        'mAP': ap(0),
        'AP50': ap(0, 0),
        'AP75': ap(0, 5),
        'APs': ap(1),
        'APm': ap(2),
        'APl': ap(3),
    }

    bins = {}
    for ai, lbl in [(0, 'all'), (4, '<8'), (5, '8-16'), (6, '16-32'), (7, '32+')]:
        r50 = R[0, :, ai, 0]
        bins[lbl] = {
            'AP': ap(ai),
            'macro_recall50': round(float(100.0 * r50[r50 >= 0].mean()), 2),
        }

    cats = gt_coco.loadCats(e.params.catIds)
    per_class = {}
    for ci, cat in enumerate(cats):
        p_all = P[:, :, ci, 0, 0]
        p_s = P[:, :, ci, 1, 0]
        p_l = P[:, :, ci, 3, 0]
        per_class[cat['name']] = {
            'mAP': round(float(100.0 * p_all[p_all >= 0].mean()), 2) if (p_all >= 0).any() else None,
            'APs': round(float(100.0 * p_s[p_s >= 0].mean()), 2) if (p_s >= 0).any() else None,
            'APl': round(float(100.0 * p_l[p_l >= 0].mean()), 2) if (p_l >= 0).any() else None,
        }

    K = len(e.params.catIds)
    A = len(AREA_RNG)
    I = len(e.params.imgIds)
    T = len(e.params.iouThrs)
    cache = {}
    for ki in range(K):
        for ai in range(4):
            gt_counts = np.zeros(I, dtype=np.int32)
            det_img_list, det_score_list, det_tp_list, det_fp_list = [], [], [], []
            base_idx = ki * A * I + ai * I
            for ii in range(I):
                ev = e.evalImgs[base_idx + ii]
                if ev is None:
                    continue
                gt_ig = np.asarray(ev['gtIgnore'], dtype=bool)
                gt_counts[ii] = int(np.count_nonzero(~gt_ig))
                n_dt = min(len(ev['dtScores']), k)
                if n_dt == 0:
                    continue
                dtm = ev['dtMatches'][:, :n_dt]
                dtig = ev['dtIgnore'][:, :n_dt].astype(bool)
                det_img_list.append(np.full(n_dt, ii, dtype=np.int32))
                det_score_list.append(np.asarray(ev['dtScores'][:n_dt], dtype=np.float64))
                det_tp_list.append(((dtm > 0) & (~dtig)).astype(np.uint8))
                det_fp_list.append(((dtm == 0) & (~dtig)).astype(np.uint8))
            if det_score_list:
                scores = np.concatenate(det_score_list)
                order = np.argsort(-scores, kind='mergesort')
                img_arr = np.concatenate(det_img_list)[order]
                tp_arr = np.concatenate(det_tp_list, axis=1)[:, order]
                fp_arr = np.concatenate(det_fp_list, axis=1)[:, order]
            else:
                img_arr = np.empty(0, dtype=np.int32)
                tp_arr = np.empty((T, 0), dtype=np.uint8)
                fp_arr = np.empty((T, 0), dtype=np.uint8)
            cache[(ki, ai)] = (gt_counts, img_arr, tp_arr, fp_arr)

    ones = np.ones(I, dtype=np.int32)
    chk = weighted_coco_metrics(cache, ones)
    for j, mn in enumerate(['mAP', 'AP50', 'AP75', 'APs', 'APm', 'APl']):
        assert abs(chk[j] - stats[mn]) < 0.015, f'{key}/{mode} {mn}: {chk[j]} vs {stats[mn]}'

    with cfile.open('wb') as f:
        pickle.dump((stats, bins, per_class, cache), f, protocol=pickle.HIGHEST_PROTOCOL)
    return key, mode, stats, bins, per_class, cache, round(time.time() - t0, 1)


def eval_bootstrap_matrix(cache: dict, wmat: np.ndarray, K: int = 10, T: int = 10):
    """Fast exact COCOeval.accumulate() over B weight vectors (shape (B, I)), outer-looping (k, a) for cache locality."""
    B = wmat.shape[0]
    ap_btka = np.full((B, T, K, 4), -1.0, dtype=np.float32)
    rec = REC_THRS.astype(np.float32)
    eps = np.float32(1e-12)
    for ki in range(K):
        for ai in range(4):
            gt_counts, img_arr, tp_arr, fp_arr = cache[(ki, ai)]
            npigs = wmat @ gt_counts  # (B,)
            if img_arr.size == 0:
                ap_btka[npigs > 0, :, ki, ai] = 0.0
                continue
            tp_i32 = tp_arr.astype(np.int32)
            fp_i32 = fp_arr.astype(np.int32)
            for b in range(B):
                npig = int(npigs[b])
                if npig == 0:
                    continue
                dw = wmat[b, img_arr]
                nz = dw > 0
                if not np.any(nz):
                    ap_btka[b, :, ki, ai] = 0.0
                    continue
                dw_nz = dw[nz]
                tp_sum = np.cumsum(tp_i32[:, nz] * dw_nz, axis=1, dtype=np.int32)
                fp_sum = np.cumsum(fp_i32[:, nz] * dw_nz, axis=1, dtype=np.int32)
                rc = tp_sum.astype(np.float32) * np.float32(1.0 / npig)
                pr = tp_sum.astype(np.float32) / (tp_sum + fp_sum + eps)
                pr_env = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
                n_col = pr_env.shape[1]
                for ti in range(T):
                    inds = np.searchsorted(rc[ti], rec, side='left')
                    valid = inds < n_col
                    ap_btka[b, ti, ki, ai] = pr_env[ti, inds[valid]].sum() * np.float32(1.0 / 101.0)

    out = np.empty((B, 6), dtype=np.float64)
    for b in range(B):
        a = ap_btka[b]
        for j, sl in enumerate([
            a[:, :, 0],
            a[0, :, 0],
            a[5, :, 0],
            a[:, :, 1],
            a[:, :, 2],
            a[:, :, 3],
        ]):
            v = sl[sl > -0.5]
            out[b, j] = float(100.0 * v.mean()) if v.size > 0 else float('nan')
    return out


def run_model_bootstrap_worker(args):
    key, mode, w_img, w_seq = args
    t0 = time.time()
    bfile = CACHE_DIR / f'{key}_{mode}_bs{w_img.shape[0]}.npz'
    if bfile.exists():
        z = np.load(bfile)
        return key, mode, z['img'], z['seq'], round(time.time() - t0, 1)
    with (CACHE_DIR / f'{key}_{mode}_k100.pkl').open('rb') as f:
        cache = pickle.load(f)[3]
    arr_img = eval_bootstrap_matrix(cache, w_img)
    arr_seq = eval_bootstrap_matrix(cache, w_seq)
    np.savez(bfile, img=arr_img, seq=arr_seq)
    return key, mode, arr_img, arr_seq, round(time.time() - t0, 1)


def summarize_delta(arr_a: np.ndarray, arr_b: np.ndarray):
    deltas = arr_a - arr_b
    names = ['mAP', 'AP50', 'AP75', 'APs', 'APm', 'APl']
    out = {}
    for j, name in enumerate(names):
        col = deltas[:, j]
        out[name] = {
            'mean_delta': round(float(col.mean()), 3),
            'std': round(float(col.std(ddof=1)), 3),
            'ci95': [round(float(np.percentile(col, 2.5)), 3), round(float(np.percentile(col, 97.5)), 3)],
            'p_le_0': round(float(np.mean(col <= 0.0)), 4),
        }
    return out


def eval_10p_sequential(key: str, std_path_str: str, lrg_path_str: str, ids: list):
    import torch
    from mmcv.ops import batched_nms

    t0 = time.time()
    def group(p):
        g = collections.defaultdict(list)
        for a in json.loads(Path(p).read_bytes()):
            x, y, w, h = a['bbox']
            g[a['image_id']].append((x, y, x + w, y + h, a['score'], a['category_id']))
        return g

    g_std, g_lrg = group(std_path_str), group(lrg_path_str)
    dets = []
    cfg = dict(type='soft_nms', method='gaussian', sigma=0.5, iou_threshold=0.6, min_score=0.001)
    for img_id in ids:
        rows = g_std[img_id] + g_lrg[img_id]
        t = torch.tensor(rows, dtype=torch.float32)
        kept_dets, keep = batched_nms(t[:, :4], t[:, 4], t[:, 5].to(torch.long), cfg)
        b_out, s_out, l_out = kept_dets[:, :4], kept_dets[:, 4], t[:, 5].to(torch.long)[keep]
        order = s_out.argsort(descending=True)[:500]
        for b, s, l in zip(b_out[order].tolist(), s_out[order].tolist(), l_out[order].tolist()):
            dets.append(dict(
                image_id=img_id,
                category_id=int(l),
                bbox=[round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2), round(float(b[3] - b[1]), 2)],
                score=round(float(s), 5),
            ))
    del g_std, g_lrg
    gc.collect()

    m100 = evaluate(str(GT_PATH), dets, 100)
    gc.collect()
    m500 = evaluate(str(GT_PATH), dets, 500)
    gc.collect()

    with contextlib.redirect_stdout(io.StringIO()):
        gt_coco = COCO(str(GT_PATH))
        pred = cap_per_image(dets, 100)
        e = COCOeval(gt_coco, gt_coco.loadRes(pred), 'bbox')
        e.params.areaRng = [[0, 1e10], [0, 64 - 1e-6], [64, 256 - 1e-6], [256, 1024 - 1e-6], [1024, 1e10]]
        e.params.areaRngLbl = ['all', '<8', '8-16', '16-32', '32+']
        e.params.maxDets = [100]
        e.evaluate()
        e.accumulate()
    bins = {}
    for i, lbl in enumerate(e.params.areaRngLbl):
        p = e.eval['precision'][:, :, :, i, 0]
        r = e.eval['recall'][0, :, i, 0]
        bins[lbl] = {
            'AP': round(float(100 * p[p >= 0].mean()), 2),
            'macro_recall50': round(float(100 * r[r >= 0].mean()), 2),
        }
    return {'@100': m100, '@500': m500, 'size_bins_100': bins}, round(time.time() - t0, 1)


def parse_scalars(run_dir_str: str):
    cands = sorted(Path(run_dir_str).rglob('scalars.json'))
    if not cands:
        return None
    pts = []
    for line in cands[-1].read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if 'loss' in row and 'iter' in row:
            pts.append(row)
    if not pts:
        return None

    def window_avg(lo, hi, key):
        vals = [p[key] for p in pts if lo <= p['iter'] <= hi and key in p]
        return round(float(np.mean(vals)), 4) if vals else None

    windows = {}
    for name, lo, hi in [
        ('iter_0500_1000', 500, 1000),
        ('iter_1500_2000', 1500, 2000),
        ('iter_2500_3000', 2500, 3000),
        ('iter_3300_3800', 3300, 3800),
        ('iter_3900_4400', 3900, 4400),
        ('iter_4400_4854', 4400, 4854),
    ]:
        windows[name] = {
            'lr_end': next((p['lr'] for p in reversed(pts) if lo <= p['iter'] <= hi), None),
            'loss': window_avg(lo, hi, 'loss'),
            'loss_cls': window_avg(lo, hi, 'loss_cls'),
            'loss_bbox': window_avg(lo, hi, 'loss_bbox'),
            'loss_dfl': window_avg(lo, hi, 'loss_dfl'),
        }
    return {
        'file': str(cands[-1]),
        'n_points': len(pts),
        'last_iter': pts[-1]['iter'],
        'last_loss': round(float(pts[-1]['loss']), 4),
        'windows': windows,
    }


def main():
    t_start = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        gt_coco = COCO(str(GT_PATH))
    ids = sorted(gt_coco.getImgIds())
    assert len(ids) == 548

    seq_to_indices = collections.defaultdict(list)
    for idx, img_id in enumerate(ids):
        seq = gt_coco.imgs[img_id]['file_name'].split('_')[0]
        seq_to_indices[seq].append(idx)
    seq_clusters = [np.array(seq_to_indices[s], dtype=np.int32) for s in sorted(seq_to_indices)]
    K_seq = len(seq_clusters)
    del gt_coco
    gc.collect()
    print(f'VAL GT: {len(ids)} images, {K_seq} drone video sequences. Stage A (3 workers, cached)...', flush=True)

    eval_jobs = []
    for key, info in MODELS.items():
        eval_jobs.append((key, 'hard', info['hard'], 100))
        eval_jobs.append((key, 'soft', info['soft'], 100))

    summary = {k: {'label': v['label'], 'train_convergence': parse_scalars(v['run_dir'])} for k, v in MODELS.items()}

    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futs_eval = [ex.submit(eval_one_file, j) for j in eval_jobs]
        for fut in concurrent.futures.as_completed(futs_eval):
            key, mode, stats, bins, pc, _, dt = fut.result()
            if mode == 'hard':
                summary[key]['hard_5p_100'] = stats
                summary[key]['hard_5p_bins_100'] = bins
                summary[key]['hard_5p_per_class'] = pc
            else:
                summary[key]['soft_5p_100'] = stats
                summary[key]['soft_5p_bins_100'] = bins
                summary[key]['soft_5p_per_class'] = pc
            print(
                f'  [{dt:5.1f}s] {key:16s} {mode:4s} | mAP={stats["mAP"]:5.2f} APs={stats["APs"]:5.2f} '
                f'AP75={stats["AP75"]:5.2f} APl={stats["APl"]:5.2f} | '
                f'<8:{bins["<8"]["AP"]:4.2f} 8-16:{bins["8-16"]["AP"]:5.2f} 16-32:{bins["16-32"]["AP"]:5.2f} 32+:{bins["32+"]["AP"]:5.2f}',
                flush=True,
            )
    gc.collect()

    # Stage B: Parallel paired bootstrap (reads compact pickles directly, 3 workers, tiny RAM)
    B = 1000
    rng = np.random.default_rng(2026)
    w_img = np.zeros((B, len(ids)), dtype=np.int32)
    draws_img = rng.integers(0, len(ids), size=(B, len(ids)))
    for b in range(B):
        w_img[b] = np.bincount(draws_img[b], minlength=len(ids))

    w_seq = np.zeros((B, len(ids)), dtype=np.int32)
    draws_seq = rng.integers(0, K_seq, size=(B, K_seq))
    for b in range(B):
        c_mult = np.bincount(draws_seq[b], minlength=K_seq)
        for ci, mult in enumerate(c_mult):
            if mult > 0:
                w_seq[b, seq_clusters[ci]] += mult

    pairs = [
        ('b1_carafe_vs_hr_dens', 'b1_carafe', 'hr_dens'),
        ('e197_vs_hr_dens', 'e197_carafe_dgqp', 'hr_dens'),
        ('e197_vs_b1_carafe', 'e197_carafe_dgqp', 'b1_carafe'),
        ('b2_dgqp_vs_hr_dens', 'b2_dgqp', 'hr_dens'),
        ('a1_ms_vs_hr_dens', 'a1_ms', 'hr_dens'),
        ('a1_ms_vs_e196_snip_ms', 'a1_ms', 'e196_snip_ms'),
    ]

    bootstrap = {'B': B, 'seed': 2026, 'n_images': len(ids), 'n_video_sequences': K_seq, 'comparisons': {}}
    print(f'\nStage B: Per-model exact bootstrap (B={B}, image N=548 & sequence-cluster K={K_seq}, 4 workers, cached)...', flush=True)
    bs_jobs = [(k, m, w_img, w_seq) for k in MODELS for m in ('hard', 'soft')]
    bs_arrays = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs_bs = [ex.submit(run_model_bootstrap_worker, j) for j in bs_jobs]
        for fut in concurrent.futures.as_completed(futs_bs):
            k, m, arr_img, arr_seq, dt = fut.result()
            bs_arrays[(k, m)] = (arr_img, arr_seq)
            print(f'  [{dt:5.1f}s] bs {k:16s} {m:4s} | mean mAP img={arr_img[:,0].mean():.2f} seq={arr_seq[:,0].mean():.2f}', flush=True)

    for cn, ma, mb in pairs:
        res = {
            'hard_5p_image_level': summarize_delta(bs_arrays[(ma, 'hard')][0], bs_arrays[(mb, 'hard')][0]),
            'hard_5p_video_cluster': summarize_delta(bs_arrays[(ma, 'hard')][1], bs_arrays[(mb, 'hard')][1]),
            'soft_5p_image_level': summarize_delta(bs_arrays[(ma, 'soft')][0], bs_arrays[(mb, 'soft')][0]),
            'soft_5p_video_cluster': summarize_delta(bs_arrays[(ma, 'soft')][1], bs_arrays[(mb, 'soft')][1]),
        }
        bootstrap['comparisons'][cn] = res
        rh_i = res['hard_5p_image_level']
        rh_s = res['hard_5p_video_cluster']
        rs_s = res['soft_5p_video_cluster']
        print(
            f'  {cn:23s} | '
            f'hard mAP img:{rh_i["mAP"]["mean_delta"]:+.2f}{rh_i["mAP"]["ci95"]} seq:{rh_s["mAP"]["ci95"]} | '
            f'soft seq mAP:{rs_s["mAP"]["mean_delta"]:+.2f}{rs_s["mAP"]["ci95"]} '
            f'APs:{rs_s["APs"]["mean_delta"]:+.2f}{rs_s["APs"]["ci95"]} '
            f'APl:{rs_s["APl"]["mean_delta"]:+.2f}{rs_s["APl"]["ci95"]}',
            flush=True,
        )
    gc.collect()

    # Save partial JSON BEFORE Stage C so bootstrap + Stage A are safely on disk
    out = {
        'generated_at_epoch': int(time.time()),
        'elapsed_sec': round(time.time() - t_start, 1),
        'val_images': len(ids),
        'val_video_sequences': K_seq,
        'models': summary,
        'tenp_hhs': {},
        'paired_bootstrap': bootstrap,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'Saved Stage A+B checkpoint -> {OUT_PATH}', flush=True)

    # Stage C: Sequential 10p Hard/Hard/Soft for B1 CARAFE-only & B2 DGQP-only (low RAM, 1 process)
    print('\nStage C: Sequential 10p Hard/Hard/Soft merges...', flush=True)
    for key in ['b1_carafe', 'b2_dgqp']:
        res10, dt = eval_10p_sequential(key, MODELS[key]['std_hard'], MODELS[key]['hard'], ids)
        out['tenp_hhs'][key] = res10
        m100, m500 = res10['@100'], res10['@500']
        print(
            f'  [{dt:5.1f}s] 10p HHS {key:10s} | @100 {m100["mAP"]:5.2f}/{m100["APs"]:5.2f} '
            f'(AP75 {m100["AP75"]:5.2f}, APl {m100["APl"]:5.2f}) | @500 {m500["mAP"]:5.2f}/{m500["APs"]:5.2f}',
            flush=True,
        )
        gc.collect()

    out['elapsed_sec'] = round(time.time() - t_start, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\nDONE -> {OUT_PATH} ({out["elapsed_sec"]}s)', flush=True)


if __name__ == '__main__':
    main()
