"""Quantitative CPU audits for CS331 V3 Stage 0-1 (requested in Antigravity <-> Codex debate).

Runs 4 fast, deterministic local CPU audits (no GPU, no external calls):
  1. E196 SNIPScaleFilter real activation rate vs existing iscrowd regions on TRAIN + A1_1 + TILES_DENS.
  2. E197 FPN_CARAFE_AMP + GFLv2Head element-level & semantic tensor mapping against K09 checkpoint.
  3. E198 RFLAAssigner vs ATSSAssigner vs RFLA-inside-GT DFL compatibility on VisDrone images @ 2000x1200.
  4. E195 10-pass 4-cell suppression matrix (Hard/Soft across inner, slice-merge, scale-merge).

Saves results to `sage-uav/docs/v3/stage1_cpu_audit.json`.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'kaggle/v3'))

OUT_JSON = ROOT / 'docs/v3/stage1_cpu_audit.json'
DS_DIR = Path(r'I:\cs331_kaggle_out\ds_khiem_v1')
K09_PATH = Path(r'I:\cs331_kaggle_out\ds_ckpts_v1\runs\A1_1\work\iter_9708.pth')
HR_INFER = Path(r'I:\cs331_kaggle_out\khiemvn\cs331-v3-tv1-hr-dens-2026\v1\infer')
STAGE0B_DIR = Path(r'I:\cs331_kaggle_out\v3_stage0b_hr_inner')


def resize_keep_ratio(w: int, h: int, max_long: int = 2000, max_short: int = 1200):
    scale = min(max_long / max(w, h), max_short / min(w, h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return nw, nh, nw / w, nh / h


def audit_1_snip_activation() -> dict:
    from src.sliced_infer import slice_windows

    datasets = {
        'train_fit': DS_DIR / 'coco/instances_train_fit.json',
        'train_monitor': DS_DIR / 'coco/instances_train_monitor.json',
        'A1_1': DS_DIR / 'syn/A1_1/instances.json',
    }
    report = {}
    all_train_imgs = []
    all_train_anns_by_img = defaultdict(list)

    for name, path in datasets.items():
        d = json.loads(path.read_text(encoding='utf-8'))
        imgs = {im['id']: im for im in d['images']}
        anns_by_img = defaultdict(list)
        for a in d['annotations']:
            anns_by_img[a['image_id']].append(a)
        if name in ('train_fit', 'train_monitor'):
            for im in d['images']:
                all_train_imgs.append((name, im))
            for iid, lst in anns_by_img.items():
                all_train_anns_by_img[(name, iid)].extend(lst)

        n_imgs = len(imgs)
        n_short_ge_1100 = 0
        short_edges = []
        n_valid = 0
        n_crowd = 0
        gt_over = {180: 0, 200: 0, 240: 0}
        snip_masked_240 = 0
        imgs_with_snip_mask = 0
        imgs_all_masked_reverted = 0

        for iid, im in imgs.items():
            nw, nh, sx, sy = resize_keep_ratio(im['width'], im['height'], 2000, 1200)
            se = min(nw, nh)
            short_edges.append(se)
            high_ok = se >= 1100
            if high_ok:
                n_short_ge_1100 += 1

            valid_scales = []
            for a in anns_by_img[iid]:
                if a.get('iscrowd', 0):
                    n_crowd += 1
                    continue
                n_valid += 1
                bw = a['bbox'][2] * sx
                bh = a['bbox'][3] * sy
                sc = math.sqrt(max(0.0, bw * bh))
                valid_scales.append(sc)
                for thr in gt_over:
                    if sc > thr:
                        gt_over[thr] += 1
            if high_ok and valid_scales:
                masked = sum(1 for sc in valid_scales if sc > 240.0)
                if masked == len(valid_scales):
                    imgs_all_masked_reverted += 1
                elif masked > 0:
                    snip_masked_240 += masked
                    imgs_with_snip_mask += 1

        report[name] = {
            'images': n_imgs,
            'short_edge_ge_1100': n_short_ge_1100,
            'short_edge_ge_1100_pct': round(100.0 * n_short_ge_1100 / max(1, n_imgs), 2),
            'short_edge_min_med_max': [min(short_edges), int(np.median(short_edges)), max(short_edges)],
            'valid_gt': n_valid,
            'orig_iscrowd': n_crowd,
            'gt_gt180_at_2000': gt_over[180],
            'gt_gt200_at_2000': gt_over[200],
            'gt_gt240_at_2000': gt_over[240],
            'snip_actually_masked_240': snip_masked_240,
            'snip_masked_pct_of_valid': round(100.0 * snip_masked_240 / max(1, n_valid), 3),
            'imgs_with_snip_mask': imgs_with_snip_mask,
            'imgs_all_masked_reverted': imgs_all_masked_reverted,
        }

    # Exact TILES_DENS geometry simulation (seed=2026, select=density, rho=0.25, min_vis=0.5, iscrowd)
    rng = np.random.default_rng(2026)
    import random
    py_rng = random.Random(2026)
    t_imgs = 0
    t_short_ge_1100 = 0
    t_short_edges = []
    t_valid = 0
    t_crowd = 0
    t_over = {180: 0, 200: 0, 240: 0}
    t_snip_masked = 0
    t_imgs_masked = 0
    t_reverted = 0

    for sp_name, im in all_train_imgs:
        w, h = im['width'], im['height']
        wins = slice_windows(w, h, grid=2, overlap=0.2)
        anns = all_train_anns_by_img[(sp_name, im['id'])]
        # Score each window by positive count with vis >= 0.5
        win_stats = []
        for win in wins:
            x0, y0, x1, y1 = win
            pos_boxes = []
            n_cr = 0
            for a in anns:
                bx, by, bw, bh = a['bbox']
                if bw <= 0 or bh <= 0:
                    continue
                ix0, iy0 = max(bx, x0), max(by, y0)
                ix1, iy1 = min(bx + bw, x1), min(by + bh, y1)
                iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
                if iw <= 0 or ih <= 0:
                    continue
                vis = (iw * ih) / (bw * bh)
                if a.get('iscrowd', 0) or vis < 0.5:
                    n_cr += 1
                else:
                    pos_boxes.append((iw, ih))
            win_stats.append((len(pos_boxes), win, pos_boxes, n_cr))
        # Density with rho=0.25 explore
        if py_rng.random() < 0.25:
            chosen = py_rng.choice(win_stats)
        else:
            chosen = max(win_stats, key=lambda x: x[0])
        _, (x0, y0, x1, y1), pos_boxes, n_cr = chosen
        tw, th = x1 - x0, y1 - y0
        t_imgs += 1
        nw, nh, sx, sy = resize_keep_ratio(tw, th, 2000, 1200)
        se = min(nw, nh)
        t_short_edges.append(se)
        high_ok = se >= 1100
        if high_ok:
            t_short_ge_1100 += 1
        t_crowd += n_cr
        t_valid += len(pos_boxes)
        scales = [math.sqrt(max(0.0, bw * sx * bh * sy)) for bw, bh in pos_boxes]
        for sc in scales:
            for thr in t_over:
                if sc > thr:
                    t_over[thr] += 1
        if high_ok and scales:
            masked = sum(1 for sc in scales if sc > 240.0)
            if masked == len(scales):
                t_reverted += 1
            elif masked > 0:
                t_snip_masked += masked
                t_imgs_masked += 1

    report['TILES_DENS_sim'] = {
        'images': t_imgs,
        'short_edge_ge_1100': t_short_ge_1100,
        'short_edge_ge_1100_pct': round(100.0 * t_short_ge_1100 / max(1, t_imgs), 2),
        'short_edge_min_med_max': [min(t_short_edges), int(np.median(t_short_edges)), max(t_short_edges)],
        'valid_gt': t_valid,
        'orig_iscrowd_plus_cut': t_crowd,
        'gt_gt180_at_2000': t_over[180],
        'gt_gt200_at_2000': t_over[200],
        'gt_gt240_at_2000': t_over[240],
        'snip_actually_masked_240': t_snip_masked,
        'snip_masked_pct_of_valid': round(100.0 * t_snip_masked / max(1, t_valid), 3),
        'imgs_with_snip_mask': t_imgs_masked,
        'imgs_all_masked_reverted': t_reverted,
    }
    return report


def audit_2_carafe_k09_mapping() -> dict:
    import mmdet
    import gfl_v2_head  # registers FPN_CARAFE_AMP and GFLv2Head
    from mmengine.config import Config
    from mmdet.registry import MODELS
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(Path(mmdet.__file__).parent / '.mim/configs/gfl/gfl_r50_fpn_1x_coco.py'))
    cfg.model.backbone.init_cfg = None
    cfg.model.bbox_head.num_classes = 10
    base_model = MODELS.build(cfg.model)

    cfg_b = Config.fromfile(str(Path(mmdet.__file__).parent / '.mim/configs/gfl/gfl_r50_fpn_1x_coco.py'))
    cfg_b.model.backbone.init_cfg = None
    cfg_b.model.neck = dict(
        type='FPN_CARAFE_AMP',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        num_outs=5,
        upsample_cfg=dict(
            type='carafe',
            up_kernel=5,
            up_group=1,
            encoder_kernel=3,
            encoder_dilation=1,
            compressed_channels=64,
        ),
    )
    cfg_b.model.bbox_head.update(
        type='GFLv2Head',
        num_classes=10,
        reg_topk=4,
        reg_channels=64,
        add_mean=True,
        loss_cls=dict(type='QualityFocalLoss', use_sigmoid=True, beta=2.0, loss_weight=1.0, activated=True),
    )
    carafe_model = MODELS.build(cfg_b.model)

    ckpt = torch.load(K09_PATH, map_location='cpu')
    sd_k09 = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    sd_new = carafe_model.state_dict()

    matched_keys, shape_mismatch, missing_keys, unexpected_keys = [], [], [], []
    matched_elems = 0
    missing_elems = 0
    unexpected_elems = 0
    semantic_suspects = []

    for k, v in sd_new.items():
        if k in sd_k09:
            if tuple(sd_k09[k].shape) == tuple(v.shape):
                matched_keys.append(k)
                matched_elems += int(v.numel())
            else:
                shape_mismatch.append({'key': k, 'k09': list(sd_k09[k].shape), 'new': list(v.shape)})
                missing_elems += int(v.numel())
        else:
            missing_keys.append(k)
            missing_elems += int(v.numel())

    for k, v in sd_k09.items():
        if k not in sd_new:
            unexpected_keys.append(k)
            unexpected_elems += int(v.numel())

    # Compare neck module metadata between base FPN and FPN_CARAFE_AMP
    neck_diff = []
    for k in sorted(k for k in matched_keys if k.startswith('neck.')):
        parts = k.split('.')
        # Inspect parent Conv2d stride/kernel in both models
        m_base = base_model
        m_new = carafe_model
        for p in parts[:-1]:
            m_base = getattr(m_base, p) if not p.isdigit() else m_base[int(p)]
            m_new = getattr(m_new, p) if not p.isdigit() else m_new[int(p)]
        s_base = getattr(m_base, 'stride', None)
        s_new = getattr(m_new, 'stride', None)
        if s_base != s_new:
            semantic_suspects.append({
                'key': k,
                'shape': list(sd_new[k].shape),
                'numel': int(sd_new[k].numel()),
                'k09_stride': s_base,
                'carafe_stride': s_new,
                'note': 'Matched by name+shape but stride/graph role differs (P6/P7 extra downsample vs smoothing conv)!',
            })
        neck_diff.append({'key': k, 'k09_stride': s_base, 'carafe_stride': s_new})

    total_new_elems = sum(int(v.numel()) for v in sd_new.values())
    total_k09_elems = sum(int(v.numel()) for v in sd_k09.values())
    suspect_elems = sum(x['numel'] for x in semantic_suspects)

    return {
        'k09_total_keys': len(sd_k09),
        'k09_total_elems': total_k09_elems,
        'new_total_keys': len(sd_new),
        'new_total_elems': total_new_elems,
        'matched_keys': len(matched_keys),
        'matched_elems': matched_elems,
        'matched_elems_pct': round(100.0 * matched_elems / total_new_elems, 2),
        'semantically_clean_elems': matched_elems - suspect_elems,
        'semantically_clean_pct': round(100.0 * (matched_elems - suspect_elems) / total_new_elems, 2),
        'missing_keys_count': len(missing_keys),
        'missing_elems': missing_elems,
        'missing_keys': missing_keys,
        'unexpected_keys': unexpected_keys,
        'unexpected_elems': unexpected_elems,
        'shape_mismatch': shape_mismatch,
        'semantic_role_mismatches': semantic_suspects,
    }


def audit_3_rfla_dfl_compatibility() -> dict:
    import mmdet
    import rfla_assigner
    from mmengine.config import Config
    from mmengine.structures import InstanceData
    from mmdet.registry import MODELS, TASK_UTILS
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    cfg = Config.fromfile(str(Path(mmdet.__file__).parent / '.mim/configs/gfl/gfl_r50_fpn_1x_coco.py'))
    cfg.model.backbone.init_cfg = None
    cfg.model.bbox_head.num_classes = 10
    model = MODELS.build(cfg.model)
    head = model.bbox_head

    atss = TASK_UTILS.build(dict(type='ATSSAssigner', topk=9))
    rfla = TASK_UTILS.build(dict(type='RFLAAssigner', topk=3, topk2=1, fraction=0.5, decay=0.5, min_pos_rfd=0.1))

    # Build a RFLA + inside-GT variant in memory for direct comparison
    def assign_rfla_inside(priors: torch.Tensor, gt_bboxes: torch.Tensor, gt_labels: torch.Tensor, rescue_outside: bool):
        rfd1 = rfla_assigner._kld_rfd(priors, gt_bboxes, erf_scale=0.5)
        pcx = (priors[:, 0] + priors[:, 2]) * 0.5
        pcy = (priors[:, 1] + priors[:, 3]) * 0.5
        in_gt = (
            (pcx[:, None] - gt_bboxes[None, :, 0] > 0.01)
            & (pcy[:, None] - gt_bboxes[None, :, 1] > 0.01)
            & (gt_bboxes[None, :, 2] - pcx[:, None] > 0.01)
            & (gt_bboxes[None, :, 3] - pcy[:, None] > 0.01)
        )
        rfd_in = torch.where(in_gt, rfd1, rfd1.new_full((), -1.0))
        k1 = min(3, priors.size(0))
        _, topk_inds1 = rfd_in.topk(k1, dim=0, largest=True)
        is_pos = torch.zeros_like(rfd_in, dtype=torch.bool)
        is_pos.scatter_(0, topk_inds1, True)
        is_pos &= (rfd_in >= 0.1)
        rfd_pos = torch.where(is_pos, rfd_in, rfd_in.new_full((), -1.0))
        best_rfd, best_gt = rfd_pos.max(dim=1)
        assigned = priors.new_full((priors.size(0),), 0, dtype=torch.long)
        pos_mask = best_rfd > 0.0
        assigned[pos_mask] = best_gt[pos_mask] + 1
        if rescue_outside:
            pos_counts = torch.bincount(assigned[pos_mask] - 1, minlength=gt_bboxes.size(0)) if pos_mask.any() else torch.zeros(gt_bboxes.size(0), dtype=torch.long)
            zero_gts = (pos_counts == 0).nonzero(as_tuple=False).squeeze(1)
            if zero_gts.numel() > 0:
                rfd2 = rfla_assigner._kld_rfd(priors, gt_bboxes[zero_gts], erf_scale=0.25)
                rfd2[pos_mask, :] = -1.0
                _, top1 = rfd2.topk(1, dim=0, largest=True)
                is_p2 = torch.zeros_like(rfd2, dtype=torch.bool)
                is_p2.scatter_(0, top1, True)
                is_p2 &= (rfd2 > 0.0)
                rfd2_p = torch.where(is_p2, rfd2, rfd2.new_full((), -1.0))
                br2, bg2 = rfd2_p.max(dim=1)
                rm = br2 > 0.0
                if rm.any():
                    assigned[rm] = zero_gts[bg2[rm]] + 1
        return assigned

    fit = json.loads((DS_DIR / 'coco/instances_train_fit.json').read_text(encoding='utf-8'))
    anns_by_img = defaultdict(list)
    for a in fit['annotations']:
        if not a.get('iscrowd', 0):
            anns_by_img[a['image_id']].append(a)

    # Deterministically sample 100 diverse TRAIN-FIT images with >= 5 valid GTs
    rng = np.random.default_rng(2026)
    elig = [im for im in fit['images'] if len(anns_by_img[im['id']]) >= 5]
    sample_idx = rng.choice(len(elig), size=min(100, len(elig)), replace=False)
    sample_imgs = [elig[i] for i in sample_idx]

    bins = ['<8', '8-16', '16-32', '32+', 'all']

    def init_stats():
        return {
            b: {
                'n_gt': 0,
                'n_gt_zero_pos': 0,
                'n_pos': 0,
                'n_pos_outside_gt': 0,
                'n_dfl_edges': 0,
                'n_dfl_neg_before_clamp': 0,
                'n_dfl_gt_regmax': 0,
                'sum_neg_overhang_strides': 0.0,
                'level_counts': [0, 0, 0, 0, 0],
            }
            for b in bins
        }

    stats = {
        'ATSS': init_stats(),
        'RFLA_current': init_stats(),
        'RFLA_strict_inside': init_stats(),
        'RFLA_inside_plus_zero_rescue': init_stats(),
    }

    strides = [8, 16, 32, 64, 128]
    anchor_cache = {}

    for im in sample_imgs:
        nw, nh, sx, sy = resize_keep_ratio(im['width'], im['height'], 2000, 1200)
        ph = int(math.ceil(nh / 32.0) * 32)
        pw = int(math.ceil(nw / 32.0) * 32)
        key = (ph, pw)
        if key not in anchor_cache:
            feat_sizes = [(ph // s, pw // s) for s in strides]
            meta = dict(img_shape=(nh, nw), ori_shape=(im['height'], im['width']), pad_shape=(ph, pw), scale_factor=(sx, sy))
            al, _ = head.get_anchors(feat_sizes, [meta], device='cpu')
            num_lvl = [x.size(0) for x in al[0]]
            flat_priors = torch.cat(al[0], dim=0)
            lvl_ids = torch.cat([torch.full((n,), li, dtype=torch.long) for li, n in enumerate(num_lvl)])
            stride_per_prior = torch.cat([torch.full((n,), strides[li], dtype=torch.float32) for li, n in enumerate(num_lvl)])
            anchor_cache[key] = (flat_priors, num_lvl, lvl_ids, stride_per_prior)
        flat_priors, num_lvl, lvl_ids, stride_per_prior = anchor_cache[key]

        anns = anns_by_img[im['id']]
        orig_scales = []
        boxes_res = []
        labels_list = []
        for a in anns:
            x, y, bw, bh = a['bbox']
            if bw <= 0 or bh <= 0:
                continue
            orig_scales.append(math.sqrt(bw * bh))
            boxes_res.append([x * sx, y * sy, (x + bw) * sx, (y + bh) * sy])
            labels_list.append(int(a['category_id']) - 1)
        if not boxes_res:
            continue
        gt_b = torch.tensor(boxes_res, dtype=torch.float32)
        gt_l = torch.tensor(labels_list, dtype=torch.long)
        gt_inst = InstanceData(bboxes=gt_b, labels=gt_l)
        pred_inst = InstanceData(priors=flat_priors)

        res_map = {
            'ATSS': atss.assign(pred_inst, num_lvl, gt_inst).gt_inds,
            'RFLA_current': rfla.assign(pred_inst, num_lvl, gt_inst).gt_inds,
            'RFLA_strict_inside': assign_rfla_inside(flat_priors, gt_b, gt_l, rescue_outside=False),
            'RFLA_inside_plus_zero_rescue': assign_rfla_inside(flat_priors, gt_b, gt_l, rescue_outside=True),
        }

        gt_bins = []
        for sc in orig_scales:
            if sc < 8.0:
                gt_bins.append('<8')
            elif sc < 16.0:
                gt_bins.append('8-16')
            elif sc < 32.0:
                gt_bins.append('16-32')
            else:
                gt_bins.append('32+')

        pcx = (flat_priors[:, 0] + flat_priors[:, 2]) * 0.5
        pcy = (flat_priors[:, 1] + flat_priors[:, 3]) * 0.5

        for mname, assigned in res_map.items():
            pos_idx = (assigned > 0).nonzero(as_tuple=False).squeeze(1)
            counts = torch.bincount(assigned[pos_idx] - 1, minlength=len(gt_bins)) if pos_idx.numel() > 0 else torch.zeros(len(gt_bins), dtype=torch.long)
            for gi, gb in enumerate(gt_bins):
                for bk in (gb, 'all'):
                    stats[mname][bk]['n_gt'] += 1
                    if int(counts[gi]) == 0:
                        stats[mname][bk]['n_gt_zero_pos'] += 1

            if pos_idx.numel() > 0:
                g_ids = assigned[pos_idx] - 1
                g_matched = gt_b[g_ids]
                st_p = stride_per_prior[pos_idx]
                lv_p = lvl_ids[pos_idx]
                # Distances in stride units (before clamping [0, 16])
                dl = (pcx[pos_idx] - g_matched[:, 0]) / st_p
                dt = (pcy[pos_idx] - g_matched[:, 1]) / st_p
                dr = (g_matched[:, 2] - pcx[pos_idx]) / st_p
                db = (g_matched[:, 3] - pcy[pos_idx]) / st_p
                dists = torch.stack([dl, dt, dr, db], dim=1)  # (P, 4)
                outside = (dists.min(dim=1).values <= 0.0)
                neg_mask = dists < 0.0
                over_mask = dists > 16.0

                for pi in range(pos_idx.numel()):
                    gb = gt_bins[int(g_ids[pi])]
                    lv = int(lv_p[pi])
                    is_out = int(outside[pi])
                    n_neg = int(neg_mask[pi].sum())
                    n_over = int(over_mask[pi].sum())
                    overhang = float((-dists[pi][neg_mask[pi]]).sum()) if n_neg > 0 else 0.0
                    for bk in (gb, 'all'):
                        s = stats[mname][bk]
                        s['n_pos'] += 1
                        s['n_pos_outside_gt'] += is_out
                        s['n_dfl_edges'] += 4
                        s['n_dfl_neg_before_clamp'] += n_neg
                        s['n_dfl_gt_regmax'] += n_over
                        s['sum_neg_overhang_strides'] += overhang
                        s['level_counts'][lv] += 1

    # Summarize percentages
    summary = {'sample_images': len(sample_imgs), 'methods': {}}
    for mname, bmap in stats.items():
        summary['methods'][mname] = {}
        for bk, s in bmap.items():
            ngt = max(1, s['n_gt'])
            npos = max(1, s['n_pos'])
            ned = max(1, s['n_dfl_edges'])
            nneg = max(1, s['n_dfl_neg_before_clamp'])
            summary['methods'][mname][bk] = {
                'n_gt': s['n_gt'],
                'zero_pos_gt_pct': round(100.0 * s['n_gt_zero_pos'] / ngt, 2),
                'pos_per_gt': round(s['n_pos'] / ngt, 3),
                'pos_outside_gt_pct': round(100.0 * s['n_pos_outside_gt'] / npos, 2),
                'dfl_neg_edge_pct': round(100.0 * s['n_dfl_neg_before_clamp'] / ned, 2),
                'mean_neg_overhang_strides': round(s['sum_neg_overhang_strides'] / nneg, 3) if s['n_dfl_neg_before_clamp'] else 0.0,
                'dfl_gt_regmax_pct': round(100.0 * s['n_dfl_gt_regmax'] / ned, 2),
                'level_pct_P3_to_P7': [round(100.0 * c / npos, 1) for c in s['level_counts']],
            }
    return summary


def audit_4_e195_suppression_matrix() -> dict:
    from mmcv.ops import batched_nms
    from src.eval_maxdets import evaluate as eval_at_k

    val_ann = DS_DIR / 'coco/instances_val.json'
    val_coco = json.loads(val_ann.read_text(encoding='utf-8'))
    img_ids = sorted(im['id'] for im in val_coco['images'])

    def load_by_img(path: Path):
        rows = json.loads(path.read_text(encoding='utf-8'))
        by = defaultdict(list)
        for r in rows:
            by[r['image_id']].append(r)
        return by

    sources = {
        'hh_std': load_by_img(HR_INFER / 'standard/val/sliced.bbox.json'),
        'hh_lrg': load_by_img(HR_INFER / 'large/val/sliced.bbox.json'),
        'sh_std': load_by_img(STAGE0B_DIR / 'standard/val/sliced_nms.bbox.json'),
        'sh_lrg': load_by_img(STAGE0B_DIR / 'large/val/sliced_nms.bbox.json'),
        'ss_std': load_by_img(STAGE0B_DIR / 'standard/val/sliced_soft.bbox.json'),
        'ss_lrg': load_by_img(STAGE0B_DIR / 'large/val/sliced_soft.bbox.json'),
    }

    combos = [
        ('Hard_Hard_Soft', 'hh_std', 'hh_lrg', 'soft'),
        ('Soft_Hard_Soft', 'sh_std', 'sh_lrg', 'soft'),
        ('Soft_Soft_Hard', 'ss_std', 'ss_lrg', 'hard'),
        ('Soft_Soft_Soft', 'ss_std', 'ss_lrg', 'soft'),
        ('Soft_Hard_Hard', 'sh_std', 'sh_lrg', 'hard'),
    ]

    out = {}
    for name, k1, k2, merge_mode in combos:
        merged = []
        for iid in img_ids:
            items = sources[k1][iid] + sources[k2][iid]
            if not items:
                continue
            boxes = torch.tensor([[r['bbox'][0], r['bbox'][1], r['bbox'][0] + r['bbox'][2], r['bbox'][1] + r['bbox'][3]] for r in items], dtype=torch.float32)
            scores = torch.tensor([r['score'] for r in items], dtype=torch.float32)
            labels = torch.tensor([r['category_id'] for r in items], dtype=torch.long)
            if merge_mode == 'soft':
                dets, keep = batched_nms(boxes, scores, labels, dict(type='soft_nms', method='gaussian', sigma=0.5, iou_threshold=0.6, min_score=0.001))
                b_out, s_out, l_out = dets[:, :4], dets[:, 4], labels[keep]
            else:
                _, keep = batched_nms(boxes, scores, labels, dict(type='nms', iou_threshold=0.6))
                b_out, s_out, l_out = boxes[keep], scores[keep], labels[keep]
            order = s_out.argsort(descending=True)[:500]
            for b, s, l in zip(b_out[order].tolist(), s_out[order].tolist(), l_out[order].tolist()):
                merged.append({
                    'image_id': iid,
                    'category_id': int(l),
                    'bbox': [round(b[0], 2), round(b[1], 2), round(b[2] - b[0], 2), round(b[3] - b[1], 2)],
                    'score': round(s, 5),
                })
        out[name] = {f'@{k}': eval_at_k(str(val_ann), merged, k) for k in (100, 500)}
    assert (out['Hard_Hard_Soft']['@100']['mAP'], out['Hard_Hard_Soft']['@100']['APs']) == (28.68, 21.34), out['Hard_Hard_Soft']
    assert (out['Soft_Soft_Soft']['@100']['mAP'], out['Soft_Soft_Soft']['@100']['APs']) == (28.59, 21.28), out['Soft_Soft_Soft']
    return out


def main():
    print('=== Running Audit 1: SNIP activation ===', flush=True)
    a1 = audit_1_snip_activation()
    print(json.dumps(a1, indent=2), flush=True)

    print('=== Running Audit 2: CARAFE/GFLv2 K09 semantic mapping ===', flush=True)
    a2 = audit_2_carafe_k09_mapping()
    print(json.dumps({k: v for k, v in a2.items() if k != 'missing_keys'}, indent=2), flush=True)

    print('=== Running Audit 3: RFLA vs ATSS DFL compatibility ===', flush=True)
    a3 = audit_3_rfla_dfl_compatibility()
    print(json.dumps(a3, indent=2), flush=True)

    print('=== Running Audit 4: E195 10p Suppression Matrix ===', flush=True)
    a4 = audit_4_e195_suppression_matrix()
    print(json.dumps(a4, indent=2), flush=True)

    full = {'audit_1_snip': a1, 'audit_2_carafe_k09': a2, 'audit_3_rfla_dfl': a3, 'audit_4_e195_matrix': a4}
    OUT_JSON.write_text(json.dumps(full, indent=2), encoding='utf-8')
    print(f'Saved full audit to {OUT_JSON}', flush=True)


if __name__ == '__main__':
    if '--only-audit4' in sys.argv:
        a4 = audit_4_e195_suppression_matrix()
        print(json.dumps(a4, indent=2), flush=True)
    else:
        main()
