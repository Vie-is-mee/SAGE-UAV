"""Cải tiến ③ — EADA: Error-Aware, Diversity-preserving Allocation of the synthesis budget.

Existing ideas we start from: OHEM / hard-example mining (spend effort where the model
fails) and "generate following the data distribution" (static). Our change: measure
errors OUT OF SAMPLE (R0_fit trained on TRAIN-FIT, errors measured on TRAIN-MONITOR),
aggregate them in cells g = (class, size bin), smooth with an empirical-Bayes prior so
small cells are not over-trusted, cap each cell and keep a share rho of the natural
distribution so the synthetic set does not collapse onto a few hard cells.

  e_g = (FN_g + 0.5*LOC_g + CLS_g + k*e_bar) / (N_g + k)        (Beta prior, strength k)
  q_g = min(cap, pi_g * e_g^gamma / Z)
  p_g = (1-rho) * q_g / sum(q) + rho * pi_g

Ablations (KE_HOACH 5.2): A2-0 static p = pi, A2-1 hard-only (rho=0, no cap), A2-2 full.
The selected error score is NOT evidence of quality (it is the objective); evidence is
recall/AP on VAL per cell and overall.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .generator import BIN_NAMES, size_bin

N_CLASSES = 10


def _iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def classify_gt(gt: list[dict], preds: list[dict], score_thr: float = 0.3, iou_tp: float = 0.5,
                iou_loc: float = 0.1) -> list[str]:
    """Label each non-crowd GT box as TP / LOC / CLS / FN (COCO-style greedy matching by score)."""
    gt = [g for g in gt if not g.get('iscrowd')]
    preds = sorted((p for p in preds if p['score'] >= score_thr), key=lambda p: -p['score'])
    status = ['FN'] * len(gt)
    used = set()
    for pi, p in enumerate(preds):  # same-class 1:1 matching
        best, bi = iou_tp, -1
        for gi, g in enumerate(gt):
            if status[gi] == 'TP' or g['category_id'] != p['category_id']:
                continue
            v = _iou(p['bbox'], g['bbox'])
            if v >= best:
                best, bi = v, gi
        if bi >= 0:
            status[bi] = 'TP'
            used.add(pi)
    for gi, g in enumerate(gt):
        if status[gi] == 'TP':
            continue
        same = max((_iou(p['bbox'], g['bbox']) for p in preds if p['category_id'] == g['category_id']), default=0)
        other = max((_iou(p['bbox'], g['bbox']) for p in preds if p['category_id'] != g['category_id']), default=0)
        if other >= iou_tp:
            status[gi] = 'CLS'
        elif same >= iou_loc:
            status[gi] = 'LOC'
    return status


def cell_of(ann: dict) -> tuple[int, int]:
    return ann['category_id'], size_bin(math.sqrt(ann['bbox'][2] * ann['bbox'][3]))


def error_table(monitor_coco: dict, predictions: list[dict], dense_thr: int = 100, **kw) -> dict:
    gt_by, pr_by = defaultdict(list), defaultdict(list)
    for a in monitor_coco['annotations']:
        gt_by[a['image_id']].append(a)
    for p in predictions:
        pr_by[p['image_id']].append(p)
    cells = defaultdict(Counter)
    dens = defaultdict(Counter)
    for im in monitor_coco['images']:
        gts = [g for g in gt_by[im['id']] if not g.get('iscrowd')]
        d = 'dense' if len(gts) >= dense_thr else 'sparse'
        for g, st in zip(gts, classify_gt(gts, pr_by[im['id']], **kw)):
            c = cell_of(g)
            cells[c][st] += 1
            cells[c]['N'] += 1
            dens[(c[0], c[1], d)][st] += 1
            dens[(c[0], c[1], d)]['N'] += 1
    return {'cells': cells, 'cells_density': dens}


def smoothed_error(cells: dict, k: float = 10.0) -> tuple[dict, float]:
    tot_err = sum(v['FN'] + 0.5 * v['LOC'] + v['CLS'] for v in cells.values())
    tot_n = sum(v['N'] for v in cells.values())
    e_bar = tot_err / max(1, tot_n)
    e = {g: (v['FN'] + 0.5 * v['LOC'] + v['CLS'] + k * e_bar) / (v['N'] + k) for g, v in cells.items()}
    return e, e_bar


def natural_pi(train_coco: dict) -> dict:
    cnt = Counter(cell_of(a) for a in train_coco['annotations'] if not a.get('iscrowd'))
    tot = sum(cnt.values())
    return {g: n / tot for g, n in cnt.items()}


def allocate(pi: dict, e: dict, mode: str = 'full', rho: float = 0.25, cap: float = 0.15,
             gamma: float = 1.0, e_default: float | None = None) -> dict:
    if mode == 'static':
        return dict(pi)
    e_default = e_default if e_default is not None else (sum(e.values()) / max(1, len(e)))
    raw = {g: pi[g] * (e.get(g, e_default) ** gamma) for g in pi}
    z = sum(raw.values())
    q = {g: v / z for g, v in raw.items()}
    if mode == 'hard_only':
        return q
    # cap with redistribution (water-filling) so that sum stays 1 and no cell exceeds cap
    cap = max(cap, 1.0 / len(q))  # a cap below 1/n is infeasible
    capped = {}
    free = dict(q)
    budget = 1.0
    while True:
        s = sum(free.values())
        over = {g for g, v in free.items() if v / s * budget > cap}
        if not over:
            capped.update({g: v / s * budget for g, v in free.items()})
            break
        for g in over:
            capped[g] = cap
            budget -= cap
            free.pop(g)
        if not free:
            break
    return {g: (1 - rho) * capped.get(g, 0.0) + rho * pi[g] for g in pi}


def paste_plan(p: dict, n_mosaics: int, per_mosaic: int, seed: int = 2026) -> list[list[tuple]]:
    """Deterministic rounding of p into n_mosaics*per_mosaic requests, shuffled over mosaics."""
    import random
    total = n_mosaics * per_mosaic
    exact = {g: v * total for g, v in p.items()}
    counts = {g: int(math.floor(v)) for g, v in exact.items()}
    rest = total - sum(counts.values())
    for g in sorted(exact, key=lambda g: -(exact[g] - counts[g]))[:rest]:
        counts[g] += 1
    reqs = [(g[0], g[1], f'c{g[0]}_s{BIN_NAMES[g[1]]}_{i}') for g, n in sorted(counts.items()) for i in range(n)]
    random.Random(seed).shuffle(reqs)
    return [reqs[m * per_mosaic:(m + 1) * per_mosaic] for m in range(n_mosaics)]
