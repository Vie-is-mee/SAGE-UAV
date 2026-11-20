"""D0: dataset statistics for VisDrone COCO files (class, size, density, sequences).

Size bins use s = sqrt(box area) in original pixels:
  <8, 8-16, 16-32 (all three are COCO 'small' < 32^2), 32-96 ('medium'), >=96 ('large').
'tiny' in this project = s < 16 (decision recorded in LICH_SU_THUC_NGHIEM.md E001).
Crowd boxes (ignored regions / others) are counted separately, never as objects.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

SEQ = re.compile(r'^(\d{7})_')
BINS = [(0, 8, '<8'), (8, 16, '8-16'), (16, 32, '16-32'), (32, 96, '32-96'), (96, 1e9, '>=96')]


def size_bin(s: float) -> str:
    for lo, hi, name in BINS:
        if lo <= s < hi:
            return name
    return '>=96'


def stats_for(coco: dict) -> dict:
    cats = {c['id']: c['name'] for c in coco['categories']}
    per_img = Counter()
    crowd_regions = set()
    cls, bins, cls_bins = Counter(), Counter(), defaultdict(Counter)
    for a in coco['annotations']:
        if a.get('iscrowd'):
            crowd_regions.add((a['image_id'], tuple(a['bbox'])))
            continue
        s = math.sqrt(a['bbox'][2] * a['bbox'][3])
        b = size_bin(s)
        name = cats[a['category_id']]
        cls[name] += 1
        bins[b] += 1
        cls_bins[name][b] += 1
        per_img[a['image_id']] += 1
    n_obj = sum(cls.values())
    counts = [per_img.get(im['id'], 0) for im in coco['images']]
    res = Counter(f"{im['width']}x{im['height']}" for im in coco['images'])
    seqs = Counter()
    unmatched = 0
    for im in coco['images']:
        m = SEQ.match(im['file_name'])
        if m:
            seqs[m.group(1)] += 1
        else:
            unmatched += 1
    q = sorted(counts)
    return dict(
        images=len(coco['images']), objects=n_obj, crowd_regions=len(crowd_regions),
        objects_per_image=dict(mean=round(statistics.mean(counts), 2), median=statistics.median(counts),
                               p90=q[int(0.9 * (len(q) - 1))], max=max(counts), zero=counts.count(0)),
        class_counts=dict(cls.most_common()),
        size_bins={k: bins.get(k, 0) for _, _, k in BINS},
        size_fraction={k: round(bins.get(k, 0) / max(1, n_obj), 4) for _, _, k in BINS},
        coco_small_fraction=round(sum(bins[k] for k in ('<8', '8-16', '16-32')) / max(1, n_obj), 4),
        tiny_fraction_s_lt_16=round((bins['<8'] + bins['8-16']) / max(1, n_obj), 4),
        class_size_bins={k: dict(v) for k, v in cls_bins.items()},
        resolutions=dict(res.most_common(8)),
        sequences=dict(groups=len(seqs), unmatched=unmatched,
                       images_per_group=dict(min=min(seqs.values()) if seqs else 0,
                                             median=statistics.median(seqs.values()) if seqs else 0,
                                             max=max(seqs.values()) if seqs else 0)),
        _seq_ids=sorted(seqs),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coco', nargs='+', required=True, help='name=path pairs, e.g. train=a.json')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report, seq_sets = {}, {}
    for pair in a.coco:
        name, path = pair.split('=', 1)
        st = stats_for(json.loads(Path(path).read_text(encoding='utf-8')))
        seq_sets[name] = set(st.pop('_seq_ids'))
        report[name] = st
    names = list(seq_sets)
    report['sequence_overlap_between_splits'] = {
        f'{x}&{y}': len(seq_sets[x] & seq_sets[y]) for i, x in enumerate(names) for y in names[i + 1:]}
    (out / 'd0_stats.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
