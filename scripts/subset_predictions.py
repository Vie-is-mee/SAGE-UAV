"""Keep only the detections of the demo images (small files for the demo app).

Usage: python scripts/subset_predictions.py --ann instances_val.json --img-dir <demo images> --dets full.bbox.json --out C0_full.json
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--ann', required=True)
ap.add_argument('--img-dir', required=True)
ap.add_argument('--dets', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
names = {p.name for p in Path(a.img_dir).glob('*.jpg')}
ids = {im['id'] for im in json.loads(Path(a.ann).read_text())['images'] if im['file_name'] in names}
dets = [d for d in json.loads(Path(a.dets).read_text()) if d['image_id'] in ids]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(dets))
print(len(ids), 'images', len(dets), 'detections')
