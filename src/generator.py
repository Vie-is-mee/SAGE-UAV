"""Controlled copy-paste + native-scale mosaic generator (shared by TV1/TV2).

This is a deliberately simple SUBSTITUTE for UAVGen's VPC-DM diffusion generator
(FLUX + ControlNet does not fit a Kaggle T4 budget). It is not a reproduction.

Mosaic: rows x cols tiles of size s (default 3 x 5 x 256 = 768 x 1280 px) so the detector's
1333x800 resize keeps objects at ~native scale (scale factor ~1.04).
Labels:
  - boxes fully inside a tile are copied (shifted);
  - boxes cut by the tile border are clipped and written as iscrowd=1 (ignored in loss and
    in evaluation) instead of producing a broken positive label;
  - pasted instances are added as normal boxes.
Pasting: instances come from a bank cropped from TRAIN-FIT only. A paste request is
(category, size_bin); an instance of that class with the closest size is chosen, its
brightness is matched to the destination (ratio clipped to [0.8, 1.25]) and it is blended
with a feathered alpha mask (VisDrone has no segmentation masks). Placement avoids
IoU > 0.1 with any existing box (incl. crowd) and stays inside the tile.
Everything is seeded; same inputs -> identical outputs.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SIZE_BINS = ((0, 8), (8, 16), (16, 32), (32, 1e9))
BIN_NAMES = ('<8', '8-16', '16-32', '>=32')


def size_bin(s: float) -> int:
    for k, (lo, hi) in enumerate(SIZE_BINS):
        if lo <= s < hi:
            return k
    return len(SIZE_BINS) - 1


def iou(a, b) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


class InstanceBank:
    """Instance crops indexed by (category, size_bin). Crops are read lazily and cached."""

    def __init__(self, coco: dict, image_dir: str, min_side: float = 3.0, max_per_cell: int = 400,
                 seed: int = 2026, exclude_truncated: bool = True):
        self.image_dir = Path(image_dir)
        names = {im['id']: im['file_name'] for im in coco['images']}
        cells = defaultdict(list)
        for a in coco['annotations']:
            if a.get('iscrowd'):
                continue
            x, y, w, h = a['bbox']
            if min(w, h) < min_side:
                continue
            if exclude_truncated and a.get('truncation', 0) > 0:
                continue
            if a.get('occlusion', 0) >= 2:  # heavily occluded crops look wrong when pasted
                continue
            cells[(a['category_id'], size_bin(math.sqrt(w * h)))].append((names[a['image_id']], (x, y, w, h)))
        rng = random.Random(seed)
        self.cells = {}
        for k, v in cells.items():
            v.sort()
            rng.shuffle(v)
            self.cells[k] = v[:max_per_cell]
        self._cache = {}

    def sources(self) -> list:
        return sorted({f for v in self.cells.values() for f, _ in v})

    def pick(self, cat: int, sbin: int, rng: random.Random):
        for b in [sbin] + sorted(range(len(SIZE_BINS)), key=lambda k: abs(k - sbin)):
            v = self.cells.get((cat, b))
            if v:
                return v[rng.randrange(len(v))]
        return None

    def crop(self, fname: str, box):
        key = (fname, tuple(box))
        if key not in self._cache:
            with Image.open(self.image_dir / fname) as im:
                x, y, w, h = box
                self._cache[key] = im.convert('RGB').crop((int(x), int(y), int(math.ceil(x + w)),
                                                           int(math.ceil(y + h))))
            if len(self._cache) > 5000:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]


def feather_mask(w: int, h: int) -> Image.Image:
    m = Image.new('L', (w, h), 255)
    r = max(0.0, 0.15 * min(w, h))
    if r >= 0.6 and w > 2 and h > 2:
        inner = Image.new('L', (w, h), 0)
        b = max(1, int(round(r)))
        inner.paste(255, (b, b, max(b + 1, w - b), max(b + 1, h - b)))
        m = inner.filter(ImageFilter.GaussianBlur(r / 2))
    return m


def paste_instance(canvas: Image.Image, crop: Image.Image, x: int, y: int):
    w, h = crop.size
    dst = canvas.crop((x, y, x + w, y + h))
    src_mean = np.asarray(crop, dtype=np.float32).mean() + 1e-3
    dst_mean = np.asarray(dst, dtype=np.float32).mean() + 1e-3
    ratio = float(np.clip(dst_mean / src_mean, 0.8, 1.25))
    adj = Image.fromarray(np.clip(np.asarray(crop, dtype=np.float32) * ratio, 0, 255).astype(np.uint8))
    canvas.paste(adj, (x, y), feather_mask(w, h))


def build_mosaics(regions: list[dict], coco: dict, image_dir: str, out_dir: str, *, n_mosaics: int,
                  rows: int = 3, cols: int = 5, tile: int = 256, paste_plan: list[list[tuple]] | None = None,
                  bank: InstanceBank | None = None, seed: int = 2026, name: str = 'syn',
                  jpeg_quality: int = 92) -> dict:
    """regions: rows from selected_regions_<method>.json (file_name, region_xywh, ...).
    paste_plan[k] = list of (category, size_bin, request_id) to paste into mosaic k."""
    rng = random.Random(seed)
    per_mosaic = rows * cols
    need = n_mosaics * per_mosaic
    if len(regions) < need:
        raise ValueError(f'need {need} regions, got {len(regions)}')
    regs = list(regions[:need])
    rng.shuffle(regs)
    anns_by_img = defaultdict(list)
    fname_to_id = {im['file_name']: im['id'] for im in coco['images']}
    for a in coco['annotations']:
        anns_by_img[a['image_id']].append(a)
    out = Path(out_dir)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    images, annotations, manifest = [], [], []
    aid = 1
    # read each source image once: group tiles by source file
    order = defaultdict(list)
    for k, r in enumerate(regs):
        order[r['file_name']].append(k)
    tiles = [None] * len(regs)
    for fname, ks in order.items():
        with Image.open(Path(image_dir) / fname) as im:
            im = im.convert('RGB')
            for k in ks:
                x, y, s, _ = regs[k]['region_xywh']
                tiles[k] = im.crop((x, y, x + s, y + s))
    stats = dict(copied=0, cut_as_crowd=0, pasted=0, paste_failed=0)
    for m in range(n_mosaics):
        canvas = Image.new('RGB', (cols * tile, rows * tile))
        boxes = []  # (x,y,w,h,cat,iscrowd,origin)
        sources = []
        for t in range(per_mosaic):
            k = m * per_mosaic + t
            r = regs[k]
            ox, oy = (t % cols) * tile, (t // cols) * tile
            canvas.paste(tiles[k].resize((tile, tile)) if tiles[k].size != (tile, tile) else tiles[k], (ox, oy))
            rx, ry, s, _ = r['region_xywh']
            sc = tile / s
            sources.append(dict(file_name=r['file_name'], region_xywh=r['region_xywh']))
            for a in anns_by_img[fname_to_id[r['file_name']]]:
                x, y, w, h = a['bbox']
                ix1, iy1 = max(x, rx), max(y, ry)
                ix2, iy2 = min(x + w, rx + s), min(y + h, ry + s)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inside = x >= rx + 1 and y >= ry + 1 and x + w <= rx + s - 1 and y + h <= ry + s - 1
                crowd = 1 if (a.get('iscrowd') or not inside) else 0
                nb = (ox + (ix1 - rx) * sc, oy + (iy1 - ry) * sc, (ix2 - ix1) * sc, (iy2 - iy1) * sc)
                if a.get('iscrowd'):
                    if a['category_id'] != 1:  # crowd is duplicated per class in the source json; keep once
                        continue
                boxes.append((*nb, a['category_id'], crowd, 'copy'))
                stats['cut_as_crowd' if crowd and not a.get('iscrowd') else 'copied'] += 1
        requests = paste_plan[m] if paste_plan else []
        for cat, sbin, req_id in requests:
            inst = bank.pick(cat, sbin, rng) if bank else None
            if inst is None:
                stats['paste_failed'] += 1
                continue
            crop = bank.crop(*inst)
            w, h = crop.size
            placed = False
            for _ in range(30):
                t = rng.randrange(per_mosaic)
                ox, oy = (t % cols) * tile, (t // cols) * tile
                if w >= tile - 2 or h >= tile - 2:
                    break
                x = ox + rng.randint(1, tile - w - 1)
                y = oy + rng.randint(1, tile - h - 1)
                cand = (x, y, w, h)
                if all(iou(cand, b[:4]) <= 0.1 for b in boxes):
                    paste_instance(canvas, crop, x, y)
                    boxes.append((x, y, w, h, cat, 0, f'paste:{req_id}'))
                    stats['pasted'] += 1
                    placed = True
                    break
            if not placed:
                stats['paste_failed'] += 1
        img_id = m + 1
        fname = f'{name}_{m:05d}.jpg'
        canvas.save(out / 'images' / fname, quality=jpeg_quality)
        images.append(dict(id=img_id, file_name=fname, width=cols * tile, height=rows * tile))
        for x, y, w, h, cat, crowd, origin in boxes:
            annotations.append(dict(id=aid, image_id=img_id, category_id=cat, bbox=[x, y, w, h],
                                    area=w * h, iscrowd=crowd, origin=origin))
            aid += 1
        manifest.append(dict(image_path=f'images/{fname}', generator_type='copy_paste_mosaic', seed=seed,
                             sources=sources, paste_requests=[list(r) for r in requests]))
    cats = [dict(id=i + 1, name=n) for i, n in enumerate(
        ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor'))]
    (out / 'instances.json').write_text(json.dumps(dict(images=images, annotations=annotations, categories=cats)))
    (out / 'synthetic_manifest.json').write_text(json.dumps(manifest))
    return dict(name=name, mosaics=n_mosaics, **stats)
