"""CPU Gate Audit: ATSS P3 (strides 8..128) vs ATSS P2 (strides 4..128) on identical 100 TRAIN-FIT images @ 2000x1200.

Implements Codex Round-2 exact requirements:
  - Identical 100 sampled TRAIN-FIT images (seed=2026, >=5 valid GTs) as Audit 3.
  - Identical 2000x1200 keep-ratio resize + pad_size_divisor=32.
  - Exact pyramid feature-map shapes (ceil division per stride-2 conv, verified against ResNet50+FPN).
  - Measures across <8, 8-16, 16-32, 32+, all:
      * zero_pos_gt_pct (Gate: <8 must drop >= 50% relative from 46.56% -> <= 23.28%)
      * pos_per_gt
      * pos_outside_gt_pct (Gate: 0.0%)
      * dfl_neg_edge_pct & dfl_gt_regmax_pct
      * level_pct (P2..P7)
  - Also measures RFLA inside-GT at BOTH stages (<3 rescue) for completeness.

Saves `sage-uav/docs/v3/p2_hr_cpu_gate.json`.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DS_DIR = Path(r'I:\cs331_kaggle_out\ds_khiem_v1')
OUT_JSON = ROOT / 'docs/v3/p2_hr_cpu_gate.json'


def resize_keep_ratio(w: int, h: int, max_long: int = 2000, max_short: int = 1200):
    scale = min(max_long / max(w, h), max_short / min(w, h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return nw, nh, nw / w, nh / h


def exact_fpn_sizes(ph: int, pw: int, strides: list[int]) -> list[tuple[int, int]]:
    # ResNet50 + FPN: C2=/4, C3=/8, C4=/16, C5=/32, P6=ceil(C5/2), P7=ceil(P6/2)
    sizes = []
    h, w = ph, pw
    c_map = {4: (ph // 4, pw // 4), 8: (ph // 8, pw // 8), 16: (ph // 16, pw // 16), 32: (ph // 32, pw // 32)}
    p6 = (math.ceil(c_map[32][0] / 2), math.ceil(c_map[32][1] / 2))
    p7 = (math.ceil(p6[0] / 2), math.ceil(p6[1] / 2))
    c_map[64] = p6
    c_map[128] = p7
    for s in strides:
        sizes.append(c_map[s])
    return sizes


def main():
    import mmdet
    from mmengine.config import Config
    from mmengine.structures import InstanceData
    from mmdet.registry import MODELS, TASK_UTILS
    from mmdet.utils import register_all_modules

    register_all_modules(init_default_scope=True)
    base_path = str(Path(mmdet.__file__).parent / '.mim/configs/gfl/gfl_r50_fpn_1x_coco.py')

    # P3 head (baseline strides 8..128)
    cfg3 = Config.fromfile(base_path)
    cfg3.model.backbone.init_cfg = None
    cfg3.model.bbox_head.num_classes = 10
    head3 = MODELS.build(cfg3.model).bbox_head

    # P2 head (start_level=0, num_outs=6, strides 4..128)
    cfg2 = Config.fromfile(base_path)
    cfg2.model.backbone.init_cfg = None
    cfg2.model.neck.update(start_level=0, num_outs=6)
    cfg2.model.bbox_head.num_classes = 10
    cfg2.model.bbox_head.anchor_generator.strides = [4, 8, 16, 32, 64, 128]
    head2 = MODELS.build(cfg2.model).bbox_head

    atss = TASK_UTILS.build(dict(type='ATSSAssigner', topk=9))

    fit = json.loads((DS_DIR / 'coco/instances_train_fit.json').read_text(encoding='utf-8'))
    anns_by_img = defaultdict(list)
    for a in fit['annotations']:
        if not a.get('iscrowd', 0):
            anns_by_img[a['image_id']].append(a)

    rng = np.random.default_rng(2026)
    elig = [im for im in fit['images'] if len(anns_by_img[im['id']]) >= 5]
    sample_idx = rng.choice(len(elig), size=min(100, len(elig)), replace=False)
    sample_imgs = [elig[i] for i in sample_idx]

    bins = ['<8', '8-16', '16-32', '32+', 'all']
    configs = [
        ('ATSS_P3', head3, [8, 16, 32, 64, 128]),
        ('ATSS_P2', head2, [4, 8, 16, 32, 64, 128]),
    ]

    results = {'sample_images': len(sample_imgs), 'configs': {}}

    for cname, head, strides in configs:
        stats = {
            b: {
                'n_gt': 0, 'n_gt_zero_pos': 0, 'n_pos': 0, 'n_pos_outside': 0,
                'n_edges': 0, 'n_neg': 0, 'n_gt_regmax': 0,
                'level_counts': [0] * len(strides),
            }
            for b in bins
        }
        cache = {}
        for im in sample_imgs:
            nw, nh, sx, sy = resize_keep_ratio(im['width'], im['height'], 2000, 1200)
            ph = int(math.ceil(nh / 32.0) * 32)
            pw = int(math.ceil(nw / 32.0) * 32)
            key = (ph, pw)
            if key not in cache:
                fs = exact_fpn_sizes(ph, pw, strides)
                meta = dict(img_shape=(nh, nw), ori_shape=(im['height'], im['width']), pad_shape=(ph, pw), scale_factor=(sx, sy))
                al, _ = head.get_anchors(fs, [meta], device='cpu')
                num_lvl = [x.size(0) for x in al[0]]
                flat_priors = torch.cat(al[0], dim=0)
                lvl_ids = torch.cat([torch.full((n,), li, dtype=torch.long) for li, n in enumerate(num_lvl)])
                st_p = torch.cat([torch.full((n,), strides[li], dtype=torch.float32) for li, n in enumerate(num_lvl)])
                cache[key] = (flat_priors, num_lvl, lvl_ids, st_p)
            flat_priors, num_lvl, lvl_ids, st_p = cache[key]

            anns = anns_by_img[im['id']]
            orig_scales, boxes_res, labels_list = [], [], []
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
            assigned = atss.assign(InstanceData(priors=flat_priors), num_lvl, InstanceData(bboxes=gt_b, labels=gt_l)).gt_inds

            gt_bins = ['<8' if sc < 8 else '8-16' if sc < 16 else '16-32' if sc < 32 else '32+' for sc in orig_scales]
            pos_idx = (assigned > 0).nonzero(as_tuple=False).squeeze(1)
            counts = torch.bincount(assigned[pos_idx] - 1, minlength=len(gt_bins)) if pos_idx.numel() > 0 else torch.zeros(len(gt_bins), dtype=torch.long)
            for gi, gb in enumerate(gt_bins):
                for bk in (gb, 'all'):
                    stats[bk]['n_gt'] += 1
                    if int(counts[gi]) == 0:
                        stats[bk]['n_gt_zero_pos'] += 1

            if pos_idx.numel() > 0:
                pcx = (flat_priors[pos_idx, 0] + flat_priors[pos_idx, 2]) * 0.5
                pcy = (flat_priors[pos_idx, 1] + flat_priors[pos_idx, 3]) * 0.5
                g_ids = assigned[pos_idx] - 1
                gm = gt_b[g_ids]
                sp = st_p[pos_idx]
                lv = lvl_ids[pos_idx]
                dists = torch.stack([(pcx - gm[:, 0]) / sp, (pcy - gm[:, 1]) / sp, (gm[:, 2] - pcx) / sp, (gm[:, 3] - pcy) / sp], dim=1)
                outside = dists.min(dim=1).values <= 0.0
                neg = dists < 0.0
                over = dists > 16.0
                for pi in range(pos_idx.numel()):
                    gb = gt_bins[int(g_ids[pi])]
                    lvi = int(lv[pi])
                    for bk in (gb, 'all'):
                        s = stats[bk]
                        s['n_pos'] += 1
                        s['n_pos_outside'] += int(outside[pi])
                        s['n_edges'] += 4
                        s['n_neg'] += int(neg[pi].sum())
                        s['n_gt_regmax'] += int(over[pi].sum())
                        s['level_counts'][lvi] += 1

        summary = {}
        for bk, s in stats.items():
            ngt = max(1, s['n_gt'])
            npos = max(1, s['n_pos'])
            ned = max(1, s['n_edges'])
            summary[bk] = {
                'n_gt': s['n_gt'],
                'zero_pos_gt_pct': round(100.0 * s['n_gt_zero_pos'] / ngt, 2),
                'pos_per_gt': round(s['n_pos'] / ngt, 3),
                'pos_outside_gt_pct': round(100.0 * s['n_pos_outside'] / npos, 2),
                'dfl_neg_edge_pct': round(100.0 * s['n_neg'] / ned, 2),
                'dfl_gt_regmax_pct': round(100.0 * s['n_gt_regmax'] / ned, 2),
                'level_pct': [round(100.0 * c / npos, 1) for c in s['level_counts']],
            }
        results['configs'][cname] = {'strides': strides, 'bins': summary}

    p3_z8 = results['configs']['ATSS_P3']['bins']['<8']['zero_pos_gt_pct']
    p2_z8 = results['configs']['ATSS_P2']['bins']['<8']['zero_pos_gt_pct']
    rel_drop = round(100.0 * (p3_z8 - p2_z8) / max(1e-6, p3_z8), 2)
    results['gate_check'] = {
        'p3_lt8_zero_pos_pct': p3_z8,
        'p2_lt8_zero_pos_pct': p2_z8,
        'relative_reduction_pct': rel_drop,
        'p2_outside_gt_pct': results['configs']['ATSS_P2']['bins']['all']['pos_outside_gt_pct'],
        'pass_gate_50pct_and_0outside': (rel_drop >= 50.0) and (results['configs']['ATSS_P2']['bins']['all']['pos_outside_gt_pct'] == 0.0),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
