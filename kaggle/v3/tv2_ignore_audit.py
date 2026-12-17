"""TV2 Independent CPU Audit (Codex Round 2 items #1 & #2 + TV2 boundary-noise/assignment study):

Part A: Exact TILES_DENS reproduction via src/tiles.py logic (verifying exact 6,471 / 261,869 / 193,220
        and resolving the -950 simulation discrepancy in stage1_cpu_audit.py), plus 3-way ignored-GT
        taxonomy (`original_crowd` vs `cut_crowd` vs `SNIP(240)`) across train_fit, train_monitor,
        A1_1, and TILES_DENS (both seed 2026 and seed 2027 preview).
Part B: Real MMDet ATSSAssigner prior-ignore & positive-loss impact (`ignore_iof_thr=-1` vs `0.5`)
        on 100 real TRAIN-FIT images + 100 exact TILES_DENS crops @ 2000x1200, broken down by source
        (`original_crowd`, `cut_crowd`, `SNIP(240)`) and GT size bin (<8, 8-16, 16-32, 32+, >=96).
Part C: Exact ResNet50+FPN P3-P7 spatial shape verification (`forward()` vs `ceil(H/s)`) and
        `RFLA_inside_both_stages` (inside-GT constraint at BOTH Stage 1 & Stage 2) vs `ATSS` vs
        `RFLA_current` on 100 real TRAIN-FIT images @ 2000x1200.

Saves results to `sage-uav/docs/v3/tv2_ignore_audit.json`.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from mmengine.structures import InstanceData
from mmdet.models.task_modules.assigners import ATSSAssigner
from mmdet.models.task_modules.prior_generators import AnchorGenerator
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'kaggle/v3'))

from src.sliced_infer import slice_windows
from src.tiles import tile_labels, _count_cut_real
from rfla_assigner import RFLAAssigner, _kld_rfd

DS_DIR = Path(r'I:\cs331_kaggle_out\ds_khiem_v1')
OUT_PATH = ROOT / 'docs/v3/tv2_ignore_audit.json'


def resize_keep_ratio_and_pad(w: int, h: int, max_long: int = 2000, max_short: int = 1200, pad_div: int = 32):
    scale = min(max_long / max(w, h), max_short / min(w, h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    ph = int(math.ceil(nh / pad_div) * pad_div)
    pw = int(math.ceil(nw / pad_div) * pad_div)
    return nw, nh, pw, ph, nw / w, nh / h


def exact_fpn_p3_p7_shapes(pad_h: int, pad_w: int) -> list[tuple[int, int]]:
    """Exact ResNet50+FPN (start_level=1, num_outs=5, add_extra_convs='on_output') output shapes."""
    # C1 stem conv stride 2 -> ceil(H/2); maxpool stride 2 -> ceil(C1/2) = C2
    c1h, c1w = (pad_h + 1) // 2, (pad_w + 1) // 2
    c2h, c2w = (c1h + 1) // 2, (c1w + 1) // 2
    c3h, c3w = (c2h + 1) // 2, (c2w + 1) // 2  # P3 (stride 8)
    c4h, c4w = (c3h + 1) // 2, (c3w + 1) // 2  # P4 (stride 16)
    c5h, c5w = (c4h + 1) // 2, (c4w + 1) // 2  # P5 (stride 32)
    # Extra convs stride 2, kernel 3, pad 1: floor((X + 2*1 - 3)/2) + 1 = floor((X - 1)/2) + 1 = ceil(X/2)
    p6h, p6w = (c5h + 1) // 2, (c5w + 1) // 2  # P6 (stride 64)
    p7h, p7w = (p6h + 1) // 2, (p6w + 1) // 2  # P7 (stride 128)
    return [(c3h, c3w), (c4h, c4w), (c5h, c5w), (p6h, p6w), (p7h, p7w)]


def simulate_exact_tiles_dens(seed: int = 2026):
    """Exact mirror of src/tiles.py build(select='density', cut_policy='iscrowd', min_vis=0.5, rho=0.25)."""
    rng = random.Random(seed)
    ann_paths = [
        DS_DIR / 'coco/instances_train_fit.json',
        DS_DIR / 'coco/instances_train_monitor.json',
    ]
    loaded = [json.loads(p.read_text(encoding='utf-8')) for p in ann_paths]
    tiles = []
    stats = dict(
        seed=seed, src_images=0, tiles=0, skipped_empty=0, annotations=0,
        positives=0, orig_crowd=0, cut_crowd=0, snip_240_masked=0,
        imgs_with_snip=0, imgs_snip_reverted=0,
    )
    for d in loaded:
        by_img = defaultdict(list)
        for a in d['annotations']:
            by_img[a['image_id']].append(a)
        for im in sorted(d['images'], key=lambda i: i['file_name']):
            stats['src_images'] += 1
            anns = by_img.get(im['id'], [])
            wins = slice_windows(im['width'], im['height'], grid=2, overlap=0.2)
            scored = []
            for k, win in enumerate(wins):
                labs = tile_labels(anns, win, min_vis=0.5, cut_policy='iscrowd')
                sc = float(sum(1 for _, _, cr in labs if cr == 0))
                if any(cr == 0 for _, _, cr in labs):
                    scored.append((sc, k, win, labs))
            if not scored:
                stats['skipped_empty'] += 1
                continue
            if rng.random() < 0.25:
                picks = rng.sample(scored, 1)
            else:
                scored.sort(key=lambda x: (-x[0], x[1]))
                picks = scored[:1]
            for _, _, win, labs in picks:
                tw, th = win[2] - win[0], win[3] - win[1]
                cut_real = _count_cut_real(anns, win, min_vis=0.5)
                # Tag each annotation explicitly with origin: pos, orig_crowd, cut_crowd
                x0, y0, x1, y1 = win
                pos_boxes, orig_cr_boxes, cut_cr_boxes = [], [], []
                for a in anns:
                    bx, by, bw, bh = a['bbox']
                    ix1, iy1, ix2, iy2 = max(bx, x0), max(by, y0), min(bx + bw, x1), min(by + bh, y1)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    vis = (ix2 - ix1) * (iy2 - iy1) / max(bw * bh, 1e-9)
                    box = [ix1 - x0, iy1 - y0, ix2 - ix1, iy2 - iy1]
                    if a.get('iscrowd'):
                        orig_cr_boxes.append(box)
                    elif vis >= 0.5:
                        pos_boxes.append((box, int(a['category_id'])))
                    else:
                        cut_cr_boxes.append(box)
                assert len(cut_cr_boxes) == cut_real
                assert len(pos_boxes) + len(orig_cr_boxes) + len(cut_cr_boxes) == len(labs)

                stats['tiles'] += 1
                stats['annotations'] += len(labs)
                stats['positives'] += len(pos_boxes)
                stats['orig_crowd'] += len(orig_cr_boxes)
                stats['cut_crowd'] += len(cut_cr_boxes)

                # SNIP(240) at 2000x1200
                nw, nh, _, _, sx, sy = resize_keep_ratio_and_pad(tw, th, 2000, 1200)
                if min(nw, nh) >= 1100 and pos_boxes:
                    masked = sum(1 for b, _ in pos_boxes if math.sqrt(max(0.0, b[2] * sx * b[3] * sy)) > 240.0)
                    if masked == len(pos_boxes):
                        stats['imgs_snip_reverted'] += 1
                    elif masked > 0:
                        stats['snip_240_masked'] += masked
                        stats['imgs_with_snip'] += 1

                tiles.append({
                    'width': tw,
                    'height': th,
                    'source': im['file_name'],
                    'pos': pos_boxes,
                    'orig_crowd': orig_cr_boxes,
                    'cut_crowd': cut_cr_boxes,
                })
    return stats, tiles


def xywh_to_xyxy_scaled(boxes, sx, sy):
    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32)
    arr = np.asarray(boxes, dtype=np.float32)
    x1 = arr[:, 0] * sx
    y1 = arr[:, 1] * sy
    x2 = (arr[:, 0] + arr[:, 2]) * sx
    y2 = (arr[:, 1] + arr[:, 3]) * sy
    return torch.from_numpy(np.stack([x1, y1, x2, y2], axis=1))


def size_bin_orig(w, h):
    s = math.sqrt(max(0.0, w * h))
    if s < 8.0:
        return '<8'
    if s < 16.0:
        return '8-16'
    if s < 32.0:
        return '16-32'
    if s < 96.0:
        return '32-96'
    return '>=96'


def audit_part_b_atss_ignore(sample_records: list[dict], label: str) -> dict:
    """Measure exact ATSSAssigner prior-ignore & positive-loss across 4 ignore configurations."""
    prior_gen = AnchorGenerator(
        ratios=[1.0], octave_base_scale=8, scales_per_octave=1, strides=[8, 16, 32, 64, 128]
    )
    assign_off = ATSSAssigner(topk=9, ignore_iof_thr=-1)
    assign_on = ATSSAssigner(topk=9, ignore_iof_thr=0.5)

    modes = ['baseline_off', 'orig_crowd_only', 'orig_plus_cut', 'orig_cut_plus_snip240']
    totals = {
        m: {
            'total_priors': 0,
            'ignored_priors': 0,
            'assigned_pos_priors': 0,
            'pos_lost_vs_baseline': 0,
            'gt_total': 0,
            'gt_zero_pos': 0,
            'gt_lost_all_pos_vs_baseline': 0,
            'by_bin': {b: {'gt': 0, 'pos_base': 0, 'pos_cur': 0, 'pos_lost': 0, 'zero_base': 0, 'zero_cur': 0}
                       for b in ['<8', '8-16', '16-32', '32-96', '>=96']},
        }
        for m in modes
    }

    for rec in sample_records:
        w, h = rec['width'], rec['height']
        nw, nh, pw, ph, sx, sy = resize_keep_ratio_and_pad(w, h, 2000, 1200)
        feat_shapes = exact_fpn_p3_p7_shapes(ph, pw)
        mlvl_priors = prior_gen.grid_priors(feat_shapes, device='cpu')
        priors = torch.cat(mlvl_priors, dim=0)
        num_level_priors = [len(p) for p in mlvl_priors]
        pred_inst = InstanceData(priors=priors)

        pos_boxes = [b for b, _ in rec['pos']]
        pos_labels = [c - 1 for _, c in rec['pos']]
        if not pos_boxes:
            continue
        gt_xyxy = xywh_to_xyxy_scaled(pos_boxes, sx, sy)
        gt_lbls = torch.tensor(pos_labels, dtype=torch.long)
        orig_bins = [size_bin_orig(b[2], b[3]) for b in pos_boxes]

        orig_cr = xywh_to_xyxy_scaled(rec['orig_crowd'], sx, sy)
        cut_cr = xywh_to_xyxy_scaled(rec['cut_crowd'], sx, sy)

        # SNIP(240) separation on valid GTs
        high_ok = min(nw, nh) >= 1100
        snip_mask = np.array([
            high_ok and math.sqrt(max(0.0, b[2] * sx * b[3] * sy)) > 240.0
            for b in pos_boxes
        ], dtype=bool)
        if snip_mask.all():
            snip_mask[:] = False

        gt_full = InstanceData(bboxes=gt_xyxy, labels=gt_lbls)
        empty_ig = InstanceData(bboxes=torch.zeros((0, 4), dtype=torch.float32))

        # Baseline (ignore_iof_thr = -1)
        res_base = assign_off.assign(pred_inst, num_level_priors, gt_full, empty_ig)
        base_inds = res_base.gt_inds.numpy()  # >0 = 1-indexed GT, 0 = bg, -1 = ignored
        base_pos_per_gt = np.bincount(base_inds[base_inds > 0] - 1, minlength=len(pos_boxes))

        # Build the 4 mode inputs
        def run_mode(mname, gt_inst_m, ig_boxes_m, assigner_m, valid_gt_indices=None):
            ig_inst = InstanceData(bboxes=ig_boxes_m)
            res = assigner_m.assign(pred_inst, num_level_priors, gt_inst_m, ig_inst)
            inds = res.gt_inds.numpy()
            t = totals[mname]
            t['total_priors'] += len(inds)
            t['ignored_priors'] += int((inds == -1).sum())
            t['assigned_pos_priors'] += int((inds > 0).sum())
            t['gt_total'] += len(pos_boxes)

            # Map back to original GT indexing
            cur_pos_per_gt = np.zeros(len(pos_boxes), dtype=np.int32)
            pos_assigned = inds[inds > 0] - 1
            if valid_gt_indices is None:
                cur_pos_per_gt = np.bincount(pos_assigned, minlength=len(pos_boxes))
            else:
                if len(pos_assigned) > 0:
                    mapped = valid_gt_indices[pos_assigned]
                    cur_pos_per_gt = np.bincount(mapped, minlength=len(pos_boxes))

            t['pos_lost_vs_baseline'] += int(np.maximum(0, base_pos_per_gt - cur_pos_per_gt).sum())
            t['gt_zero_pos'] += int((cur_pos_per_gt == 0).sum())
            t['gt_lost_all_pos_vs_baseline'] += int(((base_pos_per_gt > 0) & (cur_pos_per_gt == 0)).sum())

            for gi, bname in enumerate(orig_bins):
                bb = t['by_bin'][bname]
                bb['gt'] += 1
                bb['pos_base'] += int(base_pos_per_gt[gi])
                bb['pos_cur'] += int(cur_pos_per_gt[gi])
                bb['pos_lost'] += int(max(0, base_pos_per_gt[gi] - cur_pos_per_gt[gi]))
                bb['zero_base'] += int(base_pos_per_gt[gi] == 0)
                bb['zero_cur'] += int(cur_pos_per_gt[gi] == 0)

        run_mode('baseline_off', gt_full, torch.zeros((0, 4)), assign_off)
        run_mode('orig_crowd_only', gt_full, orig_cr, assign_on)
        orig_plus_cut = torch.cat([orig_cr, cut_cr], dim=0)
        run_mode('orig_plus_cut', gt_full, orig_plus_cut, assign_on)

        # orig + cut + SNIP(240)
        keep_idx = np.where(~snip_mask)[0]
        snip_boxes = gt_xyxy[snip_mask]
        gt_snip = InstanceData(bboxes=gt_xyxy[keep_idx], labels=gt_lbls[keep_idx])
        ig_all = torch.cat([orig_plus_cut, snip_boxes], dim=0)
        run_mode('orig_cut_plus_snip240', gt_snip, ig_all, assign_on, valid_gt_indices=keep_idx)

    # Summarize percentages cleanly
    summary = {'dataset': label, 'n_images': len(sample_records), 'modes': {}}
    for m, t in totals.items():
        base_pos = totals['baseline_off']['assigned_pos_priors']
        m_out = {
            'total_priors': t['total_priors'],
            'ignored_priors': t['ignored_priors'],
            'ignored_priors_pct': round(100.0 * t['ignored_priors'] / max(1, t['total_priors']), 3),
            'assigned_pos_priors': t['assigned_pos_priors'],
            'pos_lost_vs_baseline': t['pos_lost_vs_baseline'],
            'pos_lost_pct': round(100.0 * t['pos_lost_vs_baseline'] / max(1, base_pos), 3),
            'gt_total': t['gt_total'],
            'gt_zero_pos': t['gt_zero_pos'],
            'gt_lost_all_pos_vs_baseline': t['gt_lost_all_pos_vs_baseline'],
            'by_bin': {},
        }
        for b, bb in t['by_bin'].items():
            m_out['by_bin'][b] = {
                'gt': bb['gt'],
                'pos_base': bb['pos_base'],
                'pos_cur': bb['pos_cur'],
                'pos_lost': bb['pos_lost'],
                'pos_lost_pct': round(100.0 * bb['pos_lost'] / max(1, bb['pos_base']), 2),
                'zero_base_pct': round(100.0 * bb['zero_base'] / max(1, bb['gt']), 2),
                'zero_cur_pct': round(100.0 * bb['zero_cur'] / max(1, bb['gt']), 2),
            }
        summary['modes'][m] = m_out
    return summary


def audit_part_c_rfla_2stage_and_fpn_shapes(train_fit_records: list[dict]) -> dict:
    """Verify exact ResNet50+FPN P3-P7 output shapes and evaluate RFLA inside-GT at BOTH Stage 1 & Stage 2."""
    register_all_modules(init_default_scope=True)
    # 1. Exact forward shape verification on 3 representative padded VisDrone HR shapes
    from mmengine.config import Config
    import mmdet
    cfg = Config.fromfile(str(mmdet.__path__[0]) + '/.mim/configs/gfl/gfl_r50_fpn_1x_coco.py')
    cfg.model.backbone.init_cfg = None
    cfg.model.bbox_head.num_classes = 10
    model = MODELS.build(cfg.model).eval()
    shape_checks = {}
    with torch.no_grad():
        for (h, w) in [(1120, 2016), (1216, 1632), (1056, 1408)]:
            feats = model.extract_feat(torch.zeros(1, 3, h, w))
            actual = [tuple(f.shape[-2:]) for f in feats]
            formula = exact_fpn_p3_p7_shapes(h, w)
            ceil_div = [(math.ceil(h / s), math.ceil(w / s)) for s in (8, 16, 32, 64, 128)]
            shape_checks[f'{h}x{w}'] = {
                'actual_forward': actual,
                'exact_formula': formula,
                'ceil_H_over_s': ceil_div,
                'forward_matches_formula': actual == formula,
                'forward_matches_ceil': actual == ceil_div,
            }
            assert actual == formula, f'{actual} != {formula}'

    # 2. RFLA inside-GT both stages vs ATSS vs RFLA_current on exact forward shapes
    prior_gen = AnchorGenerator(
        ratios=[1.0], octave_base_scale=8, scales_per_octave=1, strides=[8, 16, 32, 64, 128]
    )
    atss = ATSSAssigner(topk=9, ignore_iof_thr=-1)
    rfla_cur = RFLAAssigner(topk=3, fraction=0.5)

    def rfla_inside_both(priors, gt_xyxy, gt_lbls, allow_zero_rescue=False):
        """RFLA HLA score (Stage 1 erf=0.5 + Stage 2 erf=0.25) restricted to priors strictly inside GT at BOTH stages."""
        s1_raw = _kld_rfd(priors, gt_xyxy, erf_scale=0.5)
        s2_raw = _kld_rfd(priors, gt_xyxy, erf_scale=0.25)
        cx = 0.5 * (priors[:, 0] + priors[:, 2])[:, None]
        cy = 0.5 * (priors[:, 1] + priors[:, 3])[:, None]
        inside = (
            (cx >= gt_xyxy[None, :, 0]) & (cx <= gt_xyxy[None, :, 2])
            & (cy >= gt_xyxy[None, :, 1]) & (cy <= gt_xyxy[None, :, 3])
        )
        n, m = s1_raw.shape
        pos_mask = torch.zeros((n, m), dtype=torch.bool)
        # Stage 1: top-3 strictly inside GT with RFD > 0.1
        s1 = s1_raw.masked_fill(~inside, -1.0)
        top_vals, top_idx = s1.topk(min(3, n), dim=0)
        for j in range(m):
            valid = top_vals[:, j] > 0.1
            if valid.any():
                pos_mask[top_idx[valid, j], j] = True
        # Stage 2: for GTs with < 3 positives, top-1 strictly inside GT using decayed ERF (0.25)
        s2 = s2_raw.masked_fill(~inside, -1.0)
        need2 = pos_mask.sum(dim=0) < 3
        if need2.any():
            v2, idx2 = s2[:, need2].max(dim=0)
            for loc, j in enumerate(need2.nonzero(as_tuple=False).squeeze(1).tolist()):
                if v2[loc] > 0.1:
                    pos_mask[idx2[loc], j] = True
        # Optional zero-rescue: ONLY if 0 inside priors exist, assign 1 nearest decayed-ERF prior
        if allow_zero_rescue:
            zero_gts = pos_mask.sum(dim=0) == 0
            if zero_gts.any():
                best_idx = s2_raw[:, zero_gts].argmax(dim=0)
                for loc, j in enumerate(zero_gts.nonzero(as_tuple=False).squeeze(1).tolist()):
                    pos_mask[best_idx[loc], j] = True
        scores = torch.maximum(s1_raw, s2_raw)
        assigned_gt = torch.zeros(n, dtype=torch.long)
        masked_scores = scores.masked_fill(~pos_mask, -1.0)
        max_sc, arg_gt = masked_scores.max(dim=1)
        has_pos = max_sc > -0.5
        assigned_gt[has_pos] = arg_gt[has_pos] + 1
        return assigned_gt

    variants = ['ATSS', 'RFLA_current', 'RFLA_inside_both_strict', 'RFLA_inside_both_rescue1']
    stats = {
        v: {b: {'n_gt': 0, 'zero_pos': 0, 'pos': 0, 'outside': 0, 'neg_edges': 0, 'total_edges': 0, 'lvls': [0] * 5}
            for b in ['<8', '8-16', '16-32', '32+', 'all']}
        for v in variants
    }

    for rec in train_fit_records:
        w, h = rec['width'], rec['height']
        nw, nh, pw, ph, sx, sy = resize_keep_ratio_and_pad(w, h, 2000, 1200)
        feat_shapes = exact_fpn_p3_p7_shapes(ph, pw)
        mlvl_priors = prior_gen.grid_priors(feat_shapes, device='cpu')
        priors = torch.cat(mlvl_priors, dim=0)
        num_level_priors = [len(p) for p in mlvl_priors]
        lvl_ids = np.concatenate([np.full(c, i, dtype=np.int32) for i, c in enumerate(num_level_priors)])
        strides = np.array([8, 16, 32, 64, 128], dtype=np.float32)[lvl_ids]

        pos_boxes = [b for b, _ in rec['pos']]
        pos_labels = [c - 1 for _, c in rec['pos']]
        if not pos_boxes:
            continue
        gt_xyxy = xywh_to_xyxy_scaled(pos_boxes, sx, sy)
        gt_lbls = torch.tensor(pos_labels, dtype=torch.long)
        pred_inst = InstanceData(priors=priors)
        gt_inst = InstanceData(bboxes=gt_xyxy, labels=gt_lbls)
        ig_inst = InstanceData(bboxes=torch.zeros((0, 4), dtype=torch.float32))

        bins_4 = []
        for b in pos_boxes:
            s = math.sqrt(max(0.0, b[2] * b[3]))
            bins_4.append('<8' if s < 8 else ('8-16' if s < 16 else ('16-32' if s < 32 else '32+')))

        results = {
            'ATSS': atss.assign(pred_inst, num_level_priors, gt_inst, ig_inst).gt_inds.numpy(),
            'RFLA_current': rfla_cur.assign(pred_inst, num_level_priors, gt_inst, ig_inst).gt_inds.numpy(),
            'RFLA_inside_both_strict': rfla_inside_both(priors, gt_xyxy, gt_lbls, False).numpy(),
            'RFLA_inside_both_rescue1': rfla_inside_both(priors, gt_xyxy, gt_lbls, True).numpy(),
        }

        px = (0.5 * (priors[:, 0] + priors[:, 2])).numpy()
        py = (0.5 * (priors[:, 1] + priors[:, 3])).numpy()
        gx = gt_xyxy.numpy()

        for vname, inds in results.items():
            pos_per_gt = np.bincount(inds[inds > 0] - 1, minlength=len(pos_boxes))
            for gi, bname in enumerate(bins_4):
                for key in (bname, 'all'):
                    stats[vname][key]['n_gt'] += 1
                    if pos_per_gt[gi] == 0:
                        stats[vname][key]['zero_pos'] += 1
            pos_idx = np.where(inds > 0)[0]
            for pi in pos_idx:
                gi = inds[pi] - 1
                l = px[pi] - gx[gi, 0]
                t = py[pi] - gx[gi, 1]
                r = gx[gi, 2] - px[pi]
                b = gx[gi, 3] - py[pi]
                out_flag = int(min(l, t, r, b) < 0)
                neg_e = int(l < 0) + int(t < 0) + int(r < 0) + int(b < 0)
                lv = int(lvl_ids[pi])
                for key in (bins_4[gi], 'all'):
                    st = stats[vname][key]
                    st['pos'] += 1
                    st['outside'] += out_flag
                    st['neg_edges'] += neg_e
                    st['total_edges'] += 4
                    st['lvls'][lv] += 1

    out_v = {}
    for vname, bins_d in stats.items():
        out_v[vname] = {}
        for b, st in bins_d.items():
            tot_l = max(1, sum(st['lvls']))
            out_v[vname][b] = {
                'n_gt': st['n_gt'],
                'zero_pos_gt_pct': round(100.0 * st['zero_pos'] / max(1, st['n_gt']), 2),
                'pos_per_gt': round(st['pos'] / max(1, st['n_gt']), 3),
                'pos_outside_gt_pct': round(100.0 * st['outside'] / max(1, st['pos']), 2),
                'dfl_neg_edge_pct': round(100.0 * st['neg_edges'] / max(1, st['total_edges']), 2),
                'level_pct_P3_to_P7': [round(100.0 * c / tot_l, 1) for c in st['lvls']],
            }
    return {'fpn_shape_checks': shape_checks, 'rfla_2stage_comparison': out_v}


def main():
    t0 = time.time()
    print('Part A: Exact TILES_DENS reproduction (seed 2026 & seed 2027 preview)...', flush=True)
    t26_stats, t26_tiles = simulate_exact_tiles_dens(seed=2026)
    assert (t26_stats['tiles'], t26_stats['annotations'], t26_stats['positives']) == (6471, 261869, 193220), t26_stats
    print(f'  [EXACT MATCH KAGGLE TILES_DENS s2026] tiles={t26_stats["tiles"]} anns={t26_stats["annotations"]} '
          f'pos={t26_stats["positives"]} orig_crowd={t26_stats["orig_crowd"]} cut_crowd={t26_stats["cut_crowd"]} '
          f'snip240={t26_stats["snip_240_masked"]}', flush=True)

    t27_stats, _ = simulate_exact_tiles_dens(seed=2027)
    print(f'  [EXACT PREVIEW TILES_DENS s2027]      tiles={t27_stats["tiles"]} anns={t27_stats["annotations"]} '
          f'pos={t27_stats["positives"]} orig_crowd={t27_stats["orig_crowd"]} cut_crowd={t27_stats["cut_crowd"]}', flush=True)

    # Full dataset 3-way taxonomy across train_fit, train_monitor, A1_1
    ds_tax = {}
    train_fit_records = []
    for name, rel in [
        ('train_fit', 'coco/instances_train_fit.json'),
        ('train_monitor', 'coco/instances_train_monitor.json'),
        ('A1_1', 'syn/A1_1/instances.json'),
    ]:
        d = json.loads((DS_DIR / rel).read_text(encoding='utf-8'))
        by_img = defaultdict(list)
        for a in d['annotations']:
            by_img[a['image_id']].append(a)
        n_pos = n_cr = n_snip = 0
        for im in sorted(d['images'], key=lambda i: i['file_name']):
            anns = by_img[im['id']]
            pos, orig_cr = [], []
            for a in anns:
                if a.get('iscrowd'):
                    orig_cr.append(a['bbox'])
                else:
                    pos.append((a['bbox'], int(a['category_id'])))
            n_pos += len(pos)
            n_cr += len(orig_cr)
            nw, nh, _, _, sx, sy = resize_keep_ratio_and_pad(im['width'], im['height'], 2000, 1200)
            if min(nw, nh) >= 1100 and pos:
                m = sum(1 for b, _ in pos if math.sqrt(max(0.0, b[2] * sx * b[3] * sy)) > 240.0)
                if 0 < m < len(pos):
                    n_snip += m
            if name == 'train_fit':
                train_fit_records.append({
                    'width': im['width'], 'height': im['height'], 'source': im['file_name'],
                    'pos': pos, 'orig_crowd': orig_cr, 'cut_crowd': [],
                })
        ds_tax[name] = {'images': len(d['images']), 'positives': n_pos, 'orig_crowd': n_cr, 'cut_crowd': 0, 'snip_240_masked': n_snip}
    ds_tax['TILES_DENS_s2026'] = t26_stats
    ds_tax['TILES_DENS_s2027_preview'] = t27_stats

    # Deterministic 100-image samples (same seed 2026)
    rng_s = random.Random(2026)
    sample_fit = rng_s.sample(train_fit_records, 100)
    sample_tiles = rng_s.sample(t26_tiles, 100)

    print('\nPart B: Real ATSSAssigner prior-ignore & positive-loss (100 TRAIN-FIT + 100 TILES_DENS @ 2000x1200)...', flush=True)
    part_b_fit = audit_part_b_atss_ignore(sample_fit, 'TRAIN-FIT (100 imgs @ 2000x1200)')
    part_b_tiles = audit_part_b_atss_ignore(sample_tiles, 'TILES_DENS s2026 (100 crops @ 2000x1200)')
    for pb in (part_b_fit, part_b_tiles):
        print(f"  -- {pb['dataset']} --", flush=True)
        for m, v in pb['modes'].items():
            b96 = v['by_bin']['>=96']
            print(f"    {m:22s} | ignored_priors={v['ignored_priors']:7d} ({v['ignored_priors_pct']:5.3f}%) "
                  f"| pos_lost={v['pos_lost_vs_baseline']:4d} ({v['pos_lost_pct']:5.2f}%) "
                  f"| gt_lost_all={v['gt_lost_all_pos_vs_baseline']:3d} | >=96 pos_lost={b96['pos_lost']}/{b96['pos_base']} ({b96['pos_lost_pct']}%)", flush=True)

    print('\nPart C: Exact ResNet50+FPN P3-P7 shapes & RFLA 2-stage inside-GT check (100 TRAIN-FIT @ 2000x1200)...', flush=True)
    part_c = audit_part_c_rfla_2stage_and_fpn_shapes(sample_fit)
    for k, v in part_c['fpn_shape_checks'].items():
        print(f"  FPN shape {k}: forward==formula:{v['forward_matches_formula']} forward==ceil:{v['forward_matches_ceil']} {v['actual_forward']}", flush=True)
    for vname, bd in part_c['rfla_2stage_comparison'].items():
        print(f"  {vname:25s} | <8 zero:{bd['<8']['zero_pos_gt_pct']:5.2f}% out:{bd['<8']['pos_outside_gt_pct']:5.2f}% "
              f"| 8-16 zero:{bd['8-16']['zero_pos_gt_pct']:5.2f}% out:{bd['8-16']['pos_outside_gt_pct']:5.2f}% "
              f"| all out:{bd['all']['pos_outside_gt_pct']:5.2f}% neg_dfl:{bd['all']['dfl_neg_edge_pct']:4.2f}% "
              f"| 32+ lvls:{bd['32+']['level_pct_P3_to_P7']}", flush=True)

    out = {
        'generated_at_epoch': int(time.time()),
        'elapsed_sec': round(time.time() - t0, 1),
        'part_a_exact_taxonomy': ds_tax,
        'part_b_atss_prior_ignore': {
            'train_fit_100': part_b_fit,
            'tiles_dens_100': part_b_tiles,
        },
        'part_c_fpn_shapes_and_rfla_2stage': part_c,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\nDONE -> {OUT_PATH} ({out["elapsed_sec"]}s)', flush=True)


if __name__ == '__main__':
    main()
