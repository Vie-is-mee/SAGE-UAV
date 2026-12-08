"""Cải tiến ① — SC-FRS: Scale- and Context-aware Focal Region Selection.

Existing method we start from (UAVGen FRE-DP, approximated from its description):
pick image regions that contain many objects ("density"). Our change: an object's
value depends on how small it is, how rare its class is and whether it keeps some
context margin; regions are penalised for overlapping already-chosen regions and for
cutting through boxes (cut boxes become broken labels after cropping).

  Score(r|S) = sum_{i in F(r)} w_i + l_div*|C(F(r)) \\ C(S)| - l_ov*max_s IoU(r,s) - l_cut*cut(r)
  w_i       = 1 + l_tiny*T(a_i) + l_rare*R(c_i) + l_ctx*ctx(i,r)
  T(a)      = min(1, s0/sqrt(a))            (s0 = 16 px, continuous "tininess")
  R(c)      = effective-number weight (Cui et al., CVPR 2019), beta = 0.999, scaled to [0,1]
  ctx(i,r)  = min(1, smallest margin to region border / longest object side)
  F(r)      = objects fully inside r and not yet covered by S (same image)

Selection is a global lazy greedy over all images (each image keeps its own S),
under a total budget of regions. Without the penalty terms the objective is monotone
submodular (density/tiny only: ctx(i,r) also depends on the covering region). Under a pure cardinality
budget greedy is (1-1/e)-optimal (Nemhauser et al. 1978); with the extra per-image cap the constraint is a
laminar matroid and the greedy guarantee is 1/2 (Fisher et al. 1978, part II); the overlap
and cut penalties break that guarantee on purpose (ablation A1-2 vs A1-3 measures them).

Methods (ablation ids in KE_HOACH_THUC_HIEN.md 5.1):
  random  (A1-0)  uniform random candidate regions
  density (A1-1)  w_i = 1, no penalties  -> approximation of FRE-DP
  tiny    (A1-2)  w_i = 1 + l_tiny*T(a)  only
  scfrs   (A1-3)  full score
  err     (A3)    w_i = e(c_i, b_i) from the TRAIN-MONITOR error table (③ v2): the region gain is the
                  expected number of detector errors it covers, so ③ steers the ~165k copied objects
                  instead of only the ~7.5k pasted ones (v1 lever too weak, see E009)
Uses TRAIN-FIT labels only. Geometry metrics here are NOT detection AP.
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field

import numpy as np

METHODS = ('random', 'density', 'tiny', 'scfrs', 'err')


@dataclass
class Params:
    size: int = 256
    stride: int = 128
    s0: float = 16.0
    beta: float = 0.999
    l_tiny: float = 1.0
    l_rare: float = 0.5
    l_ctx: float = 0.2
    l_div: float = 0.5
    l_ov: float = 3.0
    l_cut: float = 1.0
    max_per_image: int = 4


def class_rarity(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]:
    """Effective-number class weight (1-beta)/(1-beta^n), scaled so the rarest class = 1."""
    w = {c: (1 - beta) / (1 - beta ** max(1, n)) for c, n in counts.items()}
    top = max(w.values())
    return {c: v / top for c, v in w.items()}


def tininess(area: np.ndarray, s0: float = 16.0) -> np.ndarray:
    return np.minimum(1.0, s0 / np.sqrt(np.maximum(area, 1e-6)))


@dataclass
class ImageCands:
    image_id: int
    boxes: np.ndarray            # (n,4) x,y,w,h
    cats: np.ndarray             # (n,)
    regions: np.ndarray          # (m,3) x,y,size
    inside: np.ndarray           # (m,n) bool fully contained (1px guard)
    cut: np.ndarray              # (m,) boxes partially intersecting
    ctx: np.ndarray              # (m,n) context fraction
    chosen: list = field(default_factory=list)
    covered: np.ndarray = None
    classes_seen: set = field(default_factory=set)
    errw: np.ndarray = None      # (n,) per-object error weight e(c,b), only for method 'err'


def make_candidates(image_id, boxes, cats, width, height, p: Params) -> ImageCands:
    s = p.size
    xs = list(range(0, max(1, width - s + 1), p.stride)) or [0]
    ys = list(range(0, max(1, height - s + 1), p.stride)) or [0]
    if xs[-1] != max(0, width - s):
        xs.append(max(0, width - s))
    if ys[-1] != max(0, height - s):
        ys.append(max(0, height - s))
    regs = {(x, y) for x in xs for y in ys}
    for bx, by, bw, bh in boxes:  # object-centred candidates
        cx = int(round(bx + bw / 2 - s / 2))
        cy = int(round(by + bh / 2 - s / 2))
        regs.add((min(max(0, cx), max(0, width - s)), min(max(0, cy), max(0, height - s))))
    R = np.array(sorted(regs), dtype=np.float64).reshape(-1, 2)
    R = np.concatenate([R, np.full((len(R), 1), s)], axis=1)
    B = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    x1, y1 = B[:, 0][None], B[:, 1][None]
    x2, y2 = (B[:, 0] + B[:, 2])[None], (B[:, 1] + B[:, 3])[None]
    rx1, ry1 = R[:, 0:1], R[:, 1:2]
    rx2, ry2 = rx1 + s, ry1 + s
    inside = (x1 >= rx1 + 1) & (y1 >= ry1 + 1) & (x2 <= rx2 - 1) & (y2 <= ry2 - 1)
    inter = (np.minimum(x2, rx2) > np.maximum(x1, rx1)) & (np.minimum(y2, ry2) > np.maximum(y1, ry1))
    cut = (inter & ~inside).sum(1)
    margin = np.minimum.reduce([x1 - rx1, y1 - ry1, rx2 - x2, ry2 - y2])
    longest = np.maximum(B[:, 2], B[:, 3])[None]
    ctx = np.clip(margin / np.maximum(longest, 1.0), 0.0, 1.0).astype(np.float32)
    return ImageCands(image_id, B, np.asarray(cats), R, inside, cut, ctx,
                      covered=np.zeros(len(B), dtype=bool))


def fresh_copy(ic: ImageCands) -> ImageCands:
    """Share the (read-only) candidate matrices, reset the selection state."""
    return ImageCands(ic.image_id, ic.boxes, ic.cats, ic.regions, ic.inside, ic.cut, ic.ctx,
                      covered=np.zeros(len(ic.boxes), dtype=bool), errw=ic.errw)


def _iou_square(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[2], b[1] + b[2]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] ** 2 + b[2] ** 2 - inter)


def region_gain(ic: ImageCands, j: int, method: str, p: Params, rarity: dict, tiny_w: np.ndarray) -> float:
    fresh = ic.inside[j] & ~ic.covered
    if method == 'density':
        return float(fresh.sum())
    if method == 'err':
        return float(ic.errw[fresh].sum())
    w = 1.0 + p.l_tiny * tiny_w[fresh]
    if method == 'tiny':
        return float(w.sum())
    rare = np.array([rarity.get(int(c), 0.0) for c in ic.cats[fresh]])
    w = w + p.l_rare * rare + p.l_ctx * ic.ctx[j][fresh]
    new_cls = len({int(c) for c in ic.cats[fresh]} - ic.classes_seen)
    ov = max((_iou_square(ic.regions[j], ic.regions[k]) for k in ic.chosen), default=0.0)
    return float(w.sum() + p.l_div * new_cls - p.l_ov * ov - p.l_cut * ic.cut[j])


def select_global(images: list[ImageCands], budget: int, method: str, p: Params,
                  rarity: dict | None = None, seed: int = 2026) -> list[tuple[int, int]]:
    """Return [(image_index, region_index)] in selection order. Lazy greedy over all images."""
    if method not in METHODS:
        raise ValueError(method)
    rarity = rarity or {}
    if method == 'random':
        pool = [(i, j) for i, ic in enumerate(images) for j in range(len(ic.regions)) if ic.inside[j].any()]
        rng = random.Random(seed)
        rng.shuffle(pool)
        picked, per = [], {}
        for i, j in pool:
            if per.get(i, 0) < p.max_per_image:
                picked.append((i, j))
                per[i] = per.get(i, 0) + 1
                images[i].chosen.append(j)
                images[i].covered |= images[i].inside[j]
            if len(picked) == budget:
                break
        return picked
    tiny = [tininess(ic.boxes[:, 2] * ic.boxes[:, 3], p.s0) if len(ic.boxes) else np.zeros(0) for ic in images]
    heap = []
    for i, ic in enumerate(images):
        if not len(ic.boxes):
            continue
        for j in range(len(ic.regions)):
            if ic.inside[j].any():
                g = region_gain(ic, j, method, p, rarity, tiny[i])
                heap.append((-g, i, j))  # deterministic tie-break by (i, j)
    heapq.heapify(heap)
    picked, version = [], {}
    stamp = {}
    while heap and len(picked) < budget:
        neg, i, j = heapq.heappop(heap)
        ic = images[i]
        if len(ic.chosen) >= p.max_per_image or j in ic.chosen:
            continue
        cur = version.get(i, 0)
        if stamp.get((i, j), 0) != cur:  # stale: recompute and push back (lazy greedy)
            g = region_gain(ic, j, method, p, rarity, tiny[i])
            stamp[(i, j)] = cur
            heapq.heappush(heap, (-g, i, j))
            continue
        if -neg <= 0:
            break
        picked.append((i, j))
        ic.chosen.append(j)
        ic.covered |= ic.inside[j]
        ic.classes_seen |= {int(c) for c in ic.cats[ic.inside[j]]}
        version[i] = cur + 1
    return picked


def geometry_metrics(images: list[ImageCands], picked, p: Params) -> dict:
    """Coverage of the selected regions, measured on the same TRAIN-FIT labels (not AP)."""
    n_all = sum(len(ic.boxes) for ic in images)
    tiny_mask = [np.sqrt(ic.boxes[:, 2] * ic.boxes[:, 3]) < p.s0 if len(ic.boxes) else np.zeros(0, bool)
                 for ic in images]
    n_tiny = int(sum(m.sum() for m in tiny_mask))
    cov = cov_t = cuts = 0
    per_class_total, per_class_cov = {}, {}
    ious, ctx_vals = [], []
    for i, ic in enumerate(images):
        if not len(ic.boxes):
            continue
        for c in ic.cats:
            per_class_total[int(c)] = per_class_total.get(int(c), 0) + 1
        if not ic.chosen:
            continue
        covered = np.zeros(len(ic.boxes), bool)
        for j in ic.chosen:
            covered |= ic.inside[j]
            cuts += int(ic.cut[j])
            ctx_vals.extend(ic.ctx[j][ic.inside[j]].tolist())
        cov += int(covered.sum())
        cov_t += int((covered & tiny_mask[i]).sum())
        for c in ic.cats[covered]:
            per_class_cov[int(c)] = per_class_cov.get(int(c), 0) + 1
        ch = ic.chosen
        ious += [_iou_square(ic.regions[a], ic.regions[b]) for x, a in enumerate(ch) for b in ch[x + 1:]]
    return dict(
        regions=len(picked), objects_total=n_all, tiny_total=n_tiny,
        cov_all=round(cov / max(1, n_all), 4), cov_tiny=round(cov_t / max(1, n_tiny), 4),
        objects_in_regions=cov, tiny_in_regions=cov_t,
        objects_per_region=round(cov / max(1, len(picked)), 2),
        cut_boxes_per_region=round(cuts / max(1, len(picked)), 3),
        mean_pairwise_iou_same_image=round(float(np.mean(ious)) if ious else 0.0, 4),
        mean_context=round(float(np.mean(ctx_vals)) if ctx_vals else 0.0, 4),
        class_coverage={c: round(per_class_cov.get(c, 0) / n, 4) for c, n in sorted(per_class_total.items())},
    )
