"""Convert VisDrone2019-DET annotations to COCO for MMDetection.

Changes vs step-1 version (E001, 20/11/2026):
- Ignored regions (category 0 / score 0) and 'others' (category 11) are no longer
  dropped. They are written as ``iscrowd=1`` boxes, duplicated once per class, so
  that COCOeval ignores detections falling inside them for every class (close to
  the official VisDrone toolkit, which discards detections in ignored regions).
  MMDetection turns ``iscrowd=1`` into ``ignore_flag=1``; these boxes are never
  used as positive targets during training.
- Images are not linked or copied by default (``image_mode='none'``): the config
  points ``data_prefix`` at the original image folder. Symlink needed admin rights
  on Windows (WinError 1314); hardlink/copy are offered as fallbacks.

No benchmark result is claimed by this module.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from PIL import Image

CLASSES = ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
           'tricycle', 'awning-tricycle', 'bus', 'motor')
IGNORE_CATS = (0, 11)


def _place_images(image_dir: Path, img_dst: Path, mode: str) -> str:
    if mode == 'none':
        return 'none'
    if img_dst.exists():
        return 'exists'
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'symlink':
        try:
            img_dst.symlink_to(image_dir, target_is_directory=True)
            return 'symlink'
        except OSError:
            mode = 'hardlink'  # Windows without Developer Mode
    if mode == 'hardlink':
        img_dst.mkdir(parents=True)
        try:
            for f in image_dir.iterdir():
                os.link(f, img_dst / f.name)
            return 'hardlink'
        except OSError:
            shutil.rmtree(img_dst)
            mode = 'copy'  # different volume
    shutil.copytree(image_dir, img_dst)
    return 'copy'


def parse_rows(text: str):
    for row in text.splitlines():
        if not row.strip():
            continue
        cells = [c.strip() for c in row.strip().rstrip(',').split(',')]
        if len(cells) < 6:
            raise ValueError(f'Invalid VisDrone row: {row!r}')
        x, y, bw, bh, score = (float(c) for c in cells[:5])
        cat = int(float(cells[5]))
        trunc = int(float(cells[6])) if len(cells) > 6 and cells[6] else 0
        occ = int(float(cells[7])) if len(cells) > 7 and cells[7] else 0
        yield x, y, bw, bh, score, cat, trunc, occ


def convert_split(input_dir: str, output_root: str, split: str,
                  image_mode: str = 'none', crowd_per_class: bool = True) -> dict:
    root = Path(input_dir).resolve()
    output = Path(output_root).resolve()
    image_dir, ann_dir = root / 'images', root / 'annotations'
    if not image_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f'Expected {root}/images and {root}/annotations')
    placed = _place_images(image_dir, output / 'images' / split, image_mode)

    records, annotations = [], []
    stats = dict(objects=0, crowd_regions=0, skipped_degenerate=0, skipped_bad_cat=0)
    obj_id = 1
    files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    for img_id, img in enumerate(files, start=1):
        with Image.open(img) as im:
            w, h = im.size
        records.append(dict(id=img_id, file_name=img.name, width=w, height=h))
        txt = ann_dir / (img.stem + '.txt')
        if not txt.exists():
            raise FileNotFoundError(f'Missing annotation: {txt}')
        for x, y, bw, bh, score, cat, trunc, occ in parse_rows(txt.read_text(encoding='utf-8-sig')):
            x1, y1 = max(0.0, min(float(w), x)), max(0.0, min(float(h), y))
            x2, y2 = max(0.0, min(float(w), x + bw)), max(0.0, min(float(h), y + bh))
            if x2 <= x1 or y2 <= y1:
                stats['skipped_degenerate'] += 1
                continue
            box = [x1, y1, x2 - x1, y2 - y1]
            area = box[2] * box[3]
            if cat in IGNORE_CATS or score <= 0:
                stats['crowd_regions'] += 1
                for c in (range(1, 11) if crowd_per_class else [1]):
                    annotations.append(dict(id=obj_id, image_id=img_id, category_id=c, bbox=box,
                                            area=area, iscrowd=1, visdrone_cat=cat))
                    obj_id += 1
                continue
            if not 1 <= cat <= 10:
                stats['skipped_bad_cat'] += 1
                continue
            annotations.append(dict(id=obj_id, image_id=img_id, category_id=cat, bbox=box, area=area,
                                    iscrowd=0, truncation=trunc, occlusion=occ))
            obj_id += 1
            stats['objects'] += 1
    result = dict(info={'description': f'VisDrone2019-DET {split} -> COCO (ignore/others as iscrowd)'},
                  licenses=[], images=records, annotations=annotations,
                  categories=[dict(id=i + 1, name=n, supercategory='object') for i, n in enumerate(CLASSES)])
    (output / 'annotations').mkdir(exist_ok=True, parents=True)
    dst = output / 'annotations' / f'instances_{split}.json'
    dst.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
    return dict(split=split, images=len(records), image_placement=placed, output=str(dst), **stats)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--input', required=True, help='VisDrone2019-DET-<split> directory (images/, annotations/)')
    a.add_argument('--output-root', required=True)
    a.add_argument('--split', required=True)
    a.add_argument('--image-mode', choices=['none', 'symlink', 'hardlink', 'copy'], default='none')
    x = a.parse_args()
    print(json.dumps(convert_split(x.input, x.output_root, x.split, x.image_mode), indent=2))
