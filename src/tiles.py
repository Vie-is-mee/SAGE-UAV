"""Training tiles for slicing-aided fine-tuning (SAHI-style "SF" & SAGE-SF), matched to 2x2/20% test slices.

Modes:
  select='random'  (E017 SF_T): choose `per_image` random 2x2/20% windows per TRAIN image.
  select='density' (E020 DENS_SF): choose the window with the most positive objects (FRE-DP density control),
                   keeping a fraction `rho` (default 0.25) on random valid windows.
  select='sage'    (E018 SAGE-SF): choose the highest-scoring window using ① SC-FRS (continuous tininess
                   T(a) = min(1, 16/sqrt(a)), effective-number rarity R(c), cut-box penalty) weighted by
                   ③ EADA out-of-sample TRAIN-MONITOR error rates e(c, b), while keeping a fraction `rho`
                   (default 0.25) of images on random valid windows to preserve background diversity.

Boundary label policies (`cut_policy`):
  'iscrowd' (ours, default): visible fraction >= `min_vis` (0.5) -> clipped positive box;
                             smaller fragments -> iscrowd=1 (ignored in loss, never a broken positive).
  'naive'   (SAHI-SF ablation): visible fraction >= `min_vis` (e.g. 0.1) -> clipped positive box;
                                smaller fragments -> dropped to background (no iscrowd for cut boxes).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from src.generator import size_bin
from src.sliced_infer import slice_windows


def tile_labels(anns, win, min_vis=0.5, cut_policy='iscrowd'):
    """Clip annotations to window (x0,y0,x1,y1); returns list of (bbox_xywh_in_tile, category_id, iscrowd)."""
    x0, y0, x1, y1 = win
    out = []
    for a in anns:
        x, y, w, h = a['bbox']
        ix1, iy1, ix2, iy2 = max(x, x0), max(y, y0), min(x + w, x1), min(y + h, y1)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        vis = (ix2 - ix1) * (iy2 - iy1) / max(w * h, 1e-9)
        if a.get('iscrowd'):
            out.append(([ix1 - x0, iy1 - y0, ix2 - ix1, iy2 - iy1], a['category_id'], 1))
        elif vis >= min_vis:
            out.append(([ix1 - x0, iy1 - y0, ix2 - ix1, iy2 - iy1], a['category_id'], 0))
        elif cut_policy == 'iscrowd':
            out.append(([ix1 - x0, iy1 - y0, ix2 - ix1, iy2 - iy1], a['category_id'], 1))
        # cut_policy == 'naive': drop fragments with vis < min_vis (they become unlabeled background)
    return out


def _count_cut_real(anns, win, min_vis=0.5) -> int:
    x0, y0, x1, y1 = win
    n = 0
    for a in anns:
        if a.get('iscrowd'):
            continue
        x, y, w, h = a['bbox']
        ix1, iy1, ix2, iy2 = max(x, x0), max(y, y0), min(x + w, x1), min(y + h, y1)
        if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1) / max(w * h, 1e-9)) < min_vis:
            n += 1
    return n


def _effective_rarity(cat_counts: Counter, beta: float = 0.999) -> dict[int, float]:
    if not cat_counts:
        return {}
    raw = {c: (1.0 - beta) / (1.0 - beta ** max(1, n)) for c, n in cat_counts.items()}
    top = max(raw.values())
    return {c: v / top for c, v in raw.items()}


def _sage_window_score(anns, win, e_sm: dict, e_bar: float, rarity: dict, min_vis=0.5, cut_policy='iscrowd',
                       l_tiny: float = 1.0, l_rare: float = 0.5, l_cut: float = 0.5) -> tuple[float, list]:
    """Score a candidate tile window by ① SC-FRS (tiny + rare - cut) weighted by ③ EADA error e(c, b)."""
    labs = tile_labels(anns, win, min_vis=min_vis, cut_policy=cut_policy)
    pos = [(b, c) for b, c, cr in labs if cr == 0]
    if not pos:
        return -1e9, labs
    cut_real = _count_cut_real(anns, win, min_vis=min_vis)
    gain = 0.0
    for b, c in pos:
        s = math.sqrt(max(b[2] * b[3], 1e-6))
        e_g = e_sm.get((int(c), size_bin(s)), e_bar)
        t_w = min(1.0, 16.0 / s)
        r_w = rarity.get(int(c), 0.0)
        gain += e_g * (1.0 + l_tiny * t_w + l_rare * r_w)
    return gain - l_cut * cut_real, labs


def _crop(job):
    src, dst, win = job
    from PIL import Image
    with Image.open(src) as im:
        im.convert('RGB').crop(win).save(dst, quality=95)


def build(ann_paths, img_dir, out_dir, grid=2, overlap=0.2, per_image=1, min_vis=0.5, seed=2026, workers=4,
          select='random', cut_policy='iscrowd', errors_path='', rho=0.25):
    if select not in ('random', 'density', 'sage'):
        raise ValueError(f'unknown select={select}')
    if cut_policy not in ('iscrowd', 'naive'):
        raise ValueError(f'unknown cut_policy={cut_policy}')
    out = Path(out_dir)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    loaded = [json.loads(Path(p).read_text(encoding='utf-8')) for p in ann_paths]
    cat_counts = Counter()
    for d in loaded:
        for a in d['annotations']:
            if not a.get('iscrowd'):
                cat_counts[int(a['category_id'])] += 1
    rarity = _effective_rarity(cat_counts)

    e_sm, e_bar = {}, 0.5
    if select == 'sage':
        if not errors_path:
            raise ValueError('select="sage" requires errors_path (TRAIN-MONITOR eada_errors.json)')
        ed = json.loads(Path(errors_path).read_text(encoding='utf-8'))
        e_sm = {tuple(map(int, k.split('_'))): float(v) for k, v in ed['e_smoothed'].items()}
        e_bar = float(ed['e_bar'])

    images, annotations, jobs, cats = [], [], [], None
    stats = dict(src_images=0, tiles=0, skipped_empty=0, positives=0, cut_boxes_to_crowd=0, orig_crowd_kept=0,
                 sage_guided=0, sage_explore=0, select=select, cut_policy=cut_policy, min_vis=min_vis, rho=rho)
    for d in loaded:
        cats = cats or d['categories']
        by_img = {}
        for a in d['annotations']:
            by_img.setdefault(a['image_id'], []).append(a)
        for im in sorted(d['images'], key=lambda i: i['file_name']):
            stats['src_images'] += 1
            anns = by_img.get(im['id'], [])
            wins = slice_windows(im['width'], im['height'], grid, overlap)
            chosen_pairs = []
            if select == 'random':
                for k in sorted(rng.sample(range(len(wins)), min(per_image, len(wins)))):
                    win = wins[k]
                    labs = tile_labels(anns, win, min_vis=min_vis, cut_policy=cut_policy)
                    chosen_pairs.append((win, labs))
            else:
                scored = []
                for k, win in enumerate(wins):
                    if select == 'sage':
                        sc, labs = _sage_window_score(anns, win, e_sm, e_bar, rarity, min_vis=min_vis,
                                                      cut_policy=cut_policy)
                    else:  # select == 'density'
                        labs = tile_labels(anns, win, min_vis=min_vis, cut_policy=cut_policy)
                        sc = float(sum(1 for _, _, cr in labs if cr == 0))
                    if any(cr == 0 for _, _, cr in labs):
                        scored.append((sc, k, win, labs))
                if not scored:
                    stats['skipped_empty'] += 1
                    continue
                if rng.random() < rho:
                    picks = rng.sample(scored, min(per_image, len(scored)))
                    stats['sage_explore'] += len(picks)
                else:
                    scored.sort(key=lambda x: (-x[0], x[1]))
                    picks = scored[:per_image]
                    stats['sage_guided'] += len(picks)
                chosen_pairs = [(w, lb) for _, _, w, lb in picks]

            for win, labs in chosen_pairs:
                if not any(cr == 0 for _, _, cr in labs):
                    stats['skipped_empty'] += 1
                    continue
                tid = len(images) + 1
                fname = f'TILE_{tid:06d}.jpg'
                images.append(dict(id=tid, file_name=fname, width=win[2] - win[0], height=win[3] - win[1],
                                   source=im['file_name'], window=list(win)))
                cut_real = _count_cut_real(anns, win, min_vis=min_vis)
                if cut_policy == 'iscrowd':
                    stats['cut_boxes_to_crowd'] += cut_real
                pos_n = sum(1 for _, _, cr in labs if cr == 0)
                crowd_n = len(labs) - pos_n
                stats['positives'] += pos_n
                stats['orig_crowd_kept'] += max(0, crowd_n - (cut_real if cut_policy == 'iscrowd' else 0))
                for b, c, crowd in labs:
                    annotations.append(dict(id=len(annotations) + 1, image_id=tid, category_id=c, bbox=b,
                                            area=b[2] * b[3], iscrowd=crowd))
                jobs.append((str(Path(img_dir) / im['file_name']), str(out / 'images' / fname), tuple(win)))
    with Pool(workers) as pool:
        pool.map(_crop, jobs, chunksize=32)
    stats['tiles'] = len(images)
    (out / 'instances.json').write_text(json.dumps(dict(
        info={'description': f'2x2/{overlap} tiles select={select} cut={cut_policy} min_vis={min_vis} rho={rho} seed={seed}'},
        images=images, annotations=annotations, categories=cats)))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True, help='comma list of COCO jsons')
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-image', type=int, default=1)
    ap.add_argument('--min-vis', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--select', choices=['random', 'density', 'sage'], default='random')
    ap.add_argument('--cut-policy', choices=['iscrowd', 'naive'], default='iscrowd')
    ap.add_argument('--errors', default='')
    ap.add_argument('--rho', type=float, default=0.25)
    a = ap.parse_args()
    print(json.dumps(build(a.ann.split(','), a.img_dir, a.out, per_image=a.per_image, min_vis=a.min_vis,
                           seed=a.seed, select=a.select, cut_policy=a.cut_policy, errors_path=a.errors,
                           rho=a.rho)))


if __name__ == '__main__':
    main()
