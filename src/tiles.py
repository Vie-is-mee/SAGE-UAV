"""Training tiles for slicing-aided fine-tuning (SAHI-style "SF"), matched to the 2x2/20% test-time slices.

For every TRAIN image one of its 2x2 slice windows (same geometry as src.sliced_infer.slice_windows) is chosen at
random (seeded) and cropped. The training pipeline then resizes the tile to 1333x800 exactly like a test slice,
so objects are seen at the same ~1.7x zoom the detector meets in sliced inference.
Labels:
  - a box whose visible part inside the tile is >= `min_vis` of its area -> clipped positive box;
  - smaller visible fragments -> iscrowd=1 (ignored), never a broken positive;
  - existing crowd/ignore boxes are clipped and kept as crowd.
Tiles without any positive box are skipped. Seeded: same inputs -> identical outputs.
"""
from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

from src.sliced_infer import slice_windows


def tile_labels(anns, win, min_vis=0.5):
    """Clip annotations to window (x0,y0,x1,y1); returns list of (bbox_xywh_in_tile, category_id, iscrowd)."""
    x0, y0, x1, y1 = win
    out = []
    for a in anns:
        x, y, w, h = a['bbox']
        ix1, iy1, ix2, iy2 = max(x, x0), max(y, y0), min(x + w, x1), min(y + h, y1)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        vis = (ix2 - ix1) * (iy2 - iy1) / max(w * h, 1e-9)
        crowd = 1 if (a.get('iscrowd') or vis < min_vis) else 0
        out.append(([ix1 - x0, iy1 - y0, ix2 - ix1, iy2 - iy1], a['category_id'], crowd))
    return out


def _crop(job):
    src, dst, win = job
    from PIL import Image
    with Image.open(src) as im:
        im.convert('RGB').crop(win).save(dst, quality=95)


def build(ann_paths, img_dir, out_dir, grid=2, overlap=0.2, per_image=1, min_vis=0.5, seed=2026, workers=4):
    out = Path(out_dir)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    images, annotations, jobs, cats = [], [], [], None
    stats = dict(src_images=0, tiles=0, skipped_empty=0, positives=0, cut_as_crowd=0)
    for p in ann_paths:
        d = json.loads(Path(p).read_text())
        cats = cats or d['categories']
        by_img = {}
        for a in d['annotations']:
            by_img.setdefault(a['image_id'], []).append(a)
        for im in sorted(d['images'], key=lambda i: i['file_name']):
            stats['src_images'] += 1
            wins = slice_windows(im['width'], im['height'], grid, overlap)
            for k in sorted(rng.sample(range(len(wins)), min(per_image, len(wins)))):
                win = wins[k]
                labs = tile_labels(by_img.get(im['id'], []), win, min_vis)
                if not any(c == 0 for _, _, c in labs):
                    stats['skipped_empty'] += 1
                    continue
                tid = len(images) + 1
                fname = f'TILE_{tid:06d}.jpg'
                images.append(dict(id=tid, file_name=fname, width=win[2] - win[0], height=win[3] - win[1],
                                   source=im['file_name'], window=list(win)))
                for b, c, crowd in labs:
                    annotations.append(dict(id=len(annotations) + 1, image_id=tid, category_id=c, bbox=b,
                                            area=b[2] * b[3], iscrowd=crowd))
                    stats['positives' if not crowd else 'cut_as_crowd'] += 1
                jobs.append((str(Path(img_dir) / im['file_name']), str(out / 'images' / fname), tuple(win)))
    with Pool(workers) as pool:
        pool.map(_crop, jobs, chunksize=32)
    stats['tiles'] = len(images)
    (out / 'instances.json').write_text(json.dumps(dict(
        info={'description': f'2x2/{overlap} training tiles, {per_image}/image, min_vis {min_vis}, seed {seed}'},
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
    a = ap.parse_args()
    print(json.dumps(build(a.ann.split(','), a.img_dir, a.out, per_image=a.per_image, min_vis=a.min_vis,
                           seed=a.seed)))


if __name__ == '__main__':
    main()
