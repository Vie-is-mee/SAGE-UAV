"""Stage 3 comprehensive CPU analysis (RAM-safe, reuses v3_stage2_cache, zero hardcoded numbers):
1. Complete 2x2 Schedule x Neck matrix (4,854v vs 9,708v x FPN vs FPN_CARAFE_AMP) + E215 (CARAFE+P2 4,854v)
   on VisDrone VAL (548 images, @100), reusing cached HR-DENS and B1 CARAFE pickles/.npz from Stage 2.
2. 4 size bins (<8, 8-16, 16-32, 32+) + per-class AP (10 VisDrone classes) in ONE COCOeval pass per new file.
3. Exact paired bootstrap (B=1000, seed=2026, identical w_img & w_seq draws as stage2_analysis.py):
   - Image-level resampling (N=548 images)
   - Video-sequence cluster resampling (K=76 drone flight sequences)
4. Sequential 10-pass Hard/Hard/Soft merge (standard/sliced + large/sliced -> outer Soft-NMS)
   for E211 (HR-DENS 9,708v) and E212 (FPN_CARAFE_AMP 9,708v) AFTER worker pools close.
5. Exact training convergence curves from scalars.json.
"""
import collections
import concurrent.futures
import contextlib
import gc
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

V3_DIR = Path(__file__).resolve().parent
ROOT = V3_DIR.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V3_DIR))

from stage2_analysis import (
    BASE,
    CACHE_DIR,
    GT_PATH,
    eval_10p_sequential,
    eval_one_file,
    run_model_bootstrap_worker,
)

OUT_PATH = ROOT / 'docs/v3/stage3_analysis.json'

MODELS = {
    'hr_dens': {
        'label': 'HR-DENS 4,854v (FPN)',
        'max_iters': 4854,
        'hard': str(BASE / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'v3_stage0b_hr_inner/large/val/sliced_soft.bbox.json'),
        'std_hard': str(BASE / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/runs/DENS/work'),
    },
    'b1_carafe': {
        'label': 'E206 B1 CARAFE-only 4,854v',
        'max_iters': 4854,
        'hard': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/runs/DENS/work'),
    },
    'e211_hr9708': {
        'label': 'E211 HR-DENS 9,708v (FPN)',
        'max_iters': 9708,
        'hard': str(BASE / 'trichh/cs331-v3-tv1-hr-dens-9708-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'trichh/cs331-v3-tv1-hr-dens-9708-2026/v1/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'trichh/cs331-v3-tv1-hr-dens-9708-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'trichh/cs331-v3-tv1-hr-dens-9708-2026/v1/runs/DENS/work'),
    },
    'e212_carafe9708': {
        'label': 'E212 FPN_CARAFE_AMP 9,708v',
        'max_iters': 9708,
        'hard': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-9708-2026/v1/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-9708-2026/v1/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-9708-2026/v1/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'trichh/cs331-v3-tv1-carafe-hr-9708-2026/v1/runs/DENS/work'),
    },
    'e215_carafe_p2': {
        'label': 'E215 CARAFE+P2 4,854v',
        'max_iters': 4854,
        'hard': str(BASE / 'modal/e215_carafe_p2_hr_4854_s2026/infer/large/val/sliced.bbox.json'),
        'soft': str(BASE / 'modal/e215_carafe_p2_hr_4854_s2026/infer/large_soft/val/sliced.bbox.json'),
        'std_hard': str(BASE / 'modal/e215_carafe_p2_hr_4854_s2026/infer/standard/val/sliced.bbox.json'),
        'run_dir': str(BASE / 'modal/e215_carafe_p2_hr_4854_s2026'),
    },
}


def parse_scalars_any(run_dir_str: str, max_iters: int):
    p_dir = Path(run_dir_str)
    direct = p_dir / 'scalars.json'
    cands = [direct] if direct.is_file() else sorted(p_dir.rglob('scalars.json'))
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

    def wavg(lo, hi, key):
        vals = [float(p[key]) for p in pts if lo <= p['iter'] <= hi and key in p]
        return round(float(np.mean(vals)), 4) if vals else None

    if max_iters == 9708:
        ranges = [
            ('iter_0500_1000', 500, 1000),
            ('iter_2500_3000', 2500, 3000),
            ('iter_4400_4854', 4400, 4854),
            ('iter_5900_6472', 5900, 6472),
            ('iter_6500_7000', 6500, 7000),
            ('iter_8400_8899', 8400, 8899),
            ('iter_8920_9708', 8920, 9708),
        ]
    else:
        ranges = [
            ('iter_0500_1000', 500, 1000),
            ('iter_1500_2000', 1500, 2000),
            ('iter_2500_3000', 2500, 3000),
            ('iter_3300_3800', 3300, 3800),
            ('iter_3900_4400', 3900, 4400),
            ('iter_4400_4854', 4400, 4854),
        ]
    windows = {}
    for name, lo, hi in ranges:
        windows[name] = {
            'lr_end': next((p['lr'] for p in reversed(pts) if lo <= p['iter'] <= hi), None),
            'loss': wavg(lo, hi, 'loss'),
            'loss_cls': wavg(lo, hi, 'loss_cls'),
            'loss_bbox': wavg(lo, hi, 'loss_bbox'),
            'loss_dfl': wavg(lo, hi, 'loss_dfl'),
        }
    return {
        'file': str(cands[-1]),
        'n_points': len(pts),
        'last_iter': pts[-1]['iter'],
        'last_loss': round(float(pts[-1]['loss']), 4),
        'windows': windows,
    }


def summarize_delta_full(arr_a: np.ndarray, arr_b: np.ndarray, stats_a: dict, stats_b: dict):
    deltas = arr_a - arr_b
    names = ['mAP', 'AP50', 'AP75', 'APs', 'APm', 'APl']
    out = {}
    for j, name in enumerate(names):
        col = deltas[:, j]
        out[name] = {
            'point_delta': round(float(stats_a[name] - stats_b[name]), 2),
            'boot_mean_delta': round(float(col.mean()), 3),
            'std': round(float(col.std(ddof=1)), 3),
            'ci95': [round(float(np.percentile(col, 2.5)), 3), round(float(np.percentile(col, 97.5)), 3)],
            'p_le_0': round(float(np.mean(col <= 0.0)), 4),
            'p_ge_0': round(float(np.mean(col >= 0.0)), 4),
        }
    return out


def main():
    t_start = time.time()
    for k, info in MODELS.items():
        for mk in ('hard', 'soft', 'std_hard'):
            assert Path(info[mk]).is_file(), f'Missing {k}/{mk}: {info[mk]}'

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
    print(f'VAL GT: {len(ids)} images, {K_seq} sequences. Cache: {CACHE_DIR}', flush=True)

    eval_jobs = [(k, m, info[m], 100) for k, info in MODELS.items() for m in ('hard', 'soft')]
    summary = {
        k: {'label': v['label'], 'max_iters': v['max_iters'], 'train_convergence': parse_scalars_any(v['run_dir'], v['max_iters'])}
        for k, v in MODELS.items()
    }

    print('Stage A: COCOeval (3 workers, reusing cached hr_dens & b1_carafe)...', flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(eval_one_file, j) for j in eval_jobs]):
            key, mode, stats, bins, pc, _, dt = fut.result()
            summary[key][f'{mode}_5p_100'] = stats
            summary[key][f'{mode}_5p_bins_100'] = bins
            summary[key][f'{mode}_5p_per_class'] = pc
            print(
                f'  [{dt:5.1f}s] {key:16s} {mode:4s} | mAP={stats["mAP"]:5.2f} AP50={stats["AP50"]:5.2f} '
                f'AP75={stats["AP75"]:5.2f} APs={stats["APs"]:5.2f} APm={stats["APm"]:5.2f} APl={stats["APl"]:5.2f} | '
                f'<8:{bins["<8"]["AP"]:4.2f} 8-16:{bins["8-16"]["AP"]:5.2f} 16-32:{bins["16-32"]["AP"]:5.2f} 32+:{bins["32+"]["AP"]:5.2f}',
                flush=True,
            )
    gc.collect()

    # Stage B: Exact identical bootstrap weight draws as stage2_analysis.py (B=1000, default_rng(2026))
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
        ('e212_vs_e211', 'e212_carafe9708', 'e211_hr9708'),
        ('e212_vs_b1_carafe', 'e212_carafe9708', 'b1_carafe'),
        ('e211_vs_hr_dens', 'e211_hr9708', 'hr_dens'),
        ('e212_vs_hr_dens', 'e212_carafe9708', 'hr_dens'),
        ('e215_vs_b1_carafe', 'e215_carafe_p2', 'b1_carafe'),
        ('e215_vs_hr_dens', 'e215_carafe_p2', 'hr_dens'),
        ('b1_carafe_vs_hr_dens_check', 'b1_carafe', 'hr_dens'),
    ]

    print(f'\nStage B: Paired bootstrap (B={B}, N=548 & K={K_seq}, 3 workers, cached)...', flush=True)
    bs_jobs = [(k, m, w_img, w_seq) for k in MODELS for m in ('hard', 'soft')]
    bs_arrays = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(run_model_bootstrap_worker, j) for j in bs_jobs]):
            k, m, arr_img, arr_seq, dt = fut.result()
            bs_arrays[(k, m)] = (arr_img, arr_seq)
            print(f'  [{dt:5.1f}s] bs {k:16s} {m:4s} | mean mAP img={arr_img[:,0].mean():.2f} seq={arr_seq[:,0].mean():.2f}', flush=True)

    bootstrap = {'B': B, 'seed': 2026, 'n_images': len(ids), 'n_video_sequences': K_seq, 'comparisons': {}}
    for cn, ma, mb in pairs:
        res = {
            'hard_5p_image_level': summarize_delta_full(bs_arrays[(ma, 'hard')][0], bs_arrays[(mb, 'hard')][0], summary[ma]['hard_5p_100'], summary[mb]['hard_5p_100']),
            'hard_5p_video_cluster': summarize_delta_full(bs_arrays[(ma, 'hard')][1], bs_arrays[(mb, 'hard')][1], summary[ma]['hard_5p_100'], summary[mb]['hard_5p_100']),
            'soft_5p_image_level': summarize_delta_full(bs_arrays[(ma, 'soft')][0], bs_arrays[(mb, 'soft')][0], summary[ma]['soft_5p_100'], summary[mb]['soft_5p_100']),
            'soft_5p_video_cluster': summarize_delta_full(bs_arrays[(ma, 'soft')][1], bs_arrays[(mb, 'soft')][1], summary[ma]['soft_5p_100'], summary[mb]['soft_5p_100']),
        }
        bootstrap['comparisons'][cn] = res
        hs = res['hard_5p_video_cluster']
        ss = res['soft_5p_video_cluster']
        print(
            f'  {cn:26s} | hard seq mAP:{hs["mAP"]["point_delta"]:+.2f} {hs["mAP"]["ci95"]} APs:{hs["APs"]["point_delta"]:+.2f} {hs["APs"]["ci95"]} | '
            f'soft seq mAP:{ss["mAP"]["point_delta"]:+.2f} {ss["mAP"]["ci95"]} p<=0:{ss["mAP"]["p_le_0"]:.4f} '
            f'APs:{ss["APs"]["point_delta"]:+.2f} {ss["APs"]["ci95"]} p<=0:{ss["APs"]["p_le_0"]:.4f}',
            flush=True,
        )

    # Cross-check exact cache consistency with stage2_analysis.json
    s2_path = ROOT / 'docs/v3/stage2_analysis.json'
    if s2_path.is_file():
        s2 = json.loads(s2_path.read_text(encoding='utf-8'))
        ref = s2['paired_bootstrap']['comparisons']['b1_carafe_vs_hr_dens']['soft_5p_video_cluster']['mAP']['ci95']
        got = bootstrap['comparisons']['b1_carafe_vs_hr_dens_check']['soft_5p_video_cluster']['mAP']['ci95']
        assert ref == got, f'Cache drift detected: {ref} != {got}'
        print(f'  [VERIFY OK] b1_carafe_vs_hr_dens soft seq CI exact match vs Stage 2: {got}', flush=True)

    # Per-class & size-bin exact deltas
    deltas_detail = {}
    for cn, ma, mb in pairs[:5]:
        d = {}
        for mode in ('hard', 'soft'):
            d[mode] = {
                'bins_AP': {
                    lbl: round(summary[ma][f'{mode}_5p_bins_100'][lbl]['AP'] - summary[mb][f'{mode}_5p_bins_100'][lbl]['AP'], 2)
                    for lbl in ('all', '<8', '8-16', '16-32', '32+')
                },
                'per_class_mAP': {
                    cls: round(summary[ma][f'{mode}_5p_per_class'][cls]['mAP'] - summary[mb][f'{mode}_5p_per_class'][cls]['mAP'], 2)
                    for cls in summary[ma][f'{mode}_5p_per_class']
                },
            }
            d[mode]['n_classes_up'] = sum(1 for v in d[mode]['per_class_mAP'].values() if v > 0)
            d[mode]['n_classes_down'] = sum(1 for v in d[mode]['per_class_mAP'].values() if v < 0)
        deltas_detail[cn] = d

    gc.collect()

    out = {
        'generated_at_epoch': int(time.time()),
        'elapsed_sec': round(time.time() - t_start, 1),
        'val_images': len(ids),
        'val_video_sequences': K_seq,
        'models': summary,
        'deltas_detail': deltas_detail,
        'tenp_hhs': {},
        'paired_bootstrap': bootstrap,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\nSaved Stage A+B checkpoint -> {OUT_PATH}', flush=True)

    # Stage C: Sequential 10p Hard/Hard/Soft for E211 & E212 (low RAM, 1 process)
    print('\nStage C: Sequential 10p Hard/Hard/Soft merges (E211 & E212)...', flush=True)
    for key in ('e211_hr9708', 'e212_carafe9708'):
        res10, dt = eval_10p_sequential(key, MODELS[key]['std_hard'], MODELS[key]['hard'], ids)
        out['tenp_hhs'][key] = res10
        m100, m500 = res10['@100'], res10['@500']
        print(
            f'  [{dt:5.1f}s] 10p HHS {key:15s} | @100 {m100["mAP"]:5.2f}/{m100["APs"]:5.2f} '
            f'(AP50 {m100["AP50"]:5.2f}, AP75 {m100["AP75"]:5.2f}, APl {m100["APl"]:5.2f}) | '
            f'@500 {m500["mAP"]:5.2f}/{m500["APs"]:5.2f}',
            flush=True,
        )
        gc.collect()

    out['elapsed_sec'] = round(time.time() - t_start, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\nDONE -> {OUT_PATH} ({out["elapsed_sec"]}s)', flush=True)


if __name__ == '__main__':
    main()
