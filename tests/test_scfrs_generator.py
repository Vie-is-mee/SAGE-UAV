import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from src.generator import InstanceBank, build_mosaics, size_bin
from src.region_scfrs import Params, class_rarity, make_candidates, select_global, tininess

COLORS = {1: (255, 0, 0), 4: (0, 255, 0), 10: (0, 0, 255)}


def _scene(tmp: Path):
    """Two 600x400 images with solid coloured boxes -> label positions can be checked by pixel colour."""
    (tmp / 'img').mkdir()
    images, anns, aid = [], [], 1
    layout = {1: [(40, 40, 10, 10, 1), (300, 200, 30, 20, 4), (500, 50, 6, 6, 10), (120, 250, 8, 12, 1)],
              2: [(60, 300, 40, 30, 4), (400, 100, 12, 12, 1), (250, 60, 5, 5, 10)]}
    for iid, boxes in layout.items():
        im = Image.new('RGB', (600, 400), (90, 90, 90))
        for x, y, w, h, c in boxes:
            im.paste(COLORS[c], (x, y, x + w, y + h))
            anns.append(dict(id=aid, image_id=iid, category_id=c, bbox=[x, y, w, h], area=w * h, iscrowd=0))
            aid += 1
        im.save(tmp / 'img' / f'{iid:07d}_00001_d_{iid:07d}.png')
        images.append(dict(id=iid, file_name=f'{iid:07d}_00001_d_{iid:07d}.png', width=600, height=400))
    return dict(images=images, annotations=anns, categories=[])


def _cands(coco, p):
    per = {im['id']: [a for a in coco['annotations'] if a['image_id'] == im['id']] for im in coco['images']}
    return [make_candidates(im['id'], [a['bbox'] for a in per[im['id']]], [a['category_id'] for a in per[im['id']]],
                            im['width'], im['height'], p) for im in coco['images']]


def test_tininess_and_rarity():
    t = tininess(np.array([4.0, 256.0, 1024.0]))
    assert t[0] == 1.0 and abs(t[1] - 1.0) < 1e-9 and abs(t[2] - 0.5) < 1e-9
    r = class_rarity({1: 1000, 2: 10})
    assert r[2] == 1.0 and r[1] < r[2]


def test_greedy_deterministic_and_budget():
    with tempfile.TemporaryDirectory() as t:
        coco = _scene(Path(t))
        p = Params(size=128, stride=64, max_per_image=2)
        for m in ('random', 'density', 'tiny', 'scfrs'):
            a = select_global(_cands(coco, p), 3, m, p, {1: 1.0, 4: .5, 10: 1.0})
            b = select_global(_cands(coco, p), 3, m, p, {1: 1.0, 4: .5, 10: 1.0})
            assert a == b and 0 < len(a) <= 3


def test_mosaic_labels_match_pixels_and_cut_boxes_are_crowd():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        coco = _scene(tmp)
        regions = [dict(file_name=coco['images'][0]['file_name'], region_xywh=[0, 0, 128, 128]),
                   dict(file_name=coco['images'][0]['file_name'], region_xywh=[280, 180, 128, 128]),
                   dict(file_name=coco['images'][1]['file_name'], region_xywh=[30, 280, 128, 128]),
                   dict(file_name=coco['images'][1]['file_name'], region_xywh=[200, 40, 64, 64])]  # cuts nothing
        bank = InstanceBank(coco, str(tmp / 'img'), min_side=3)
        plan = [[(10, size_bin(5), 'r0'), (1, size_bin(10), 'r1')]]
        r = build_mosaics(regions, coco, str(tmp / 'img'), str(tmp / 'out'), n_mosaics=1, rows=2, cols=2, tile=128,
                          paste_plan=plan, bank=bank, seed=1)
        out = json.loads((tmp / 'out' / 'instances.json').read_text())
        im = np.asarray(Image.open(tmp / 'out' / 'images' / out['images'][0]['file_name']).convert('RGB')).astype(int)
        assert out['images'][0]['width'] == 256 and r['copied'] >= 3
        for a in out['annotations']:
            if a['iscrowd'] or a['origin'] != 'copy':
                continue
            x, y, w, h = a['bbox']
            cx, cy = int(x + w / 2), int(y + h / 2)
            # JPEG -> allow tolerance; centre pixel must carry the class colour
            assert np.abs(im[cy, cx] - np.array(COLORS[a['category_id']])).max() < 60
        assert r['pasted'] + r['paste_failed'] == 2


def test_eada_classify_and_allocate():
    from src.eada import allocate, classify_gt, paste_plan
    gt = [dict(category_id=1, bbox=[0, 0, 10, 10]), dict(category_id=1, bbox=[50, 50, 10, 10]),
          dict(category_id=4, bbox=[100, 100, 20, 20]), dict(category_id=4, bbox=[200, 200, 20, 20])]
    pr = [dict(category_id=1, bbox=[0, 0, 10, 10], score=.9),      # TP
          dict(category_id=1, bbox=[53, 53, 10, 10], score=.9),    # IoU ~0.32 -> LOC
          dict(category_id=1, bbox=[100, 100, 20, 20], score=.9)]  # wrong class -> CLS
    assert classify_gt(gt, pr) == ['TP', 'LOC', 'CLS', 'FN']
    pi = {(1, 0): .7, (4, 2): .2, (10, 1): .1}
    e = {(1, 0): .1, (4, 2): .5, (10, 1): .9}
    for mode in ('static', 'hard_only', 'full'):
        p = allocate(pi, e, mode)
        assert abs(sum(p.values()) - 1) < 1e-9
    full = allocate(pi, e, 'full', rho=.25, cap=.5)
    assert full[(10, 1)] > pi[(10, 1)] and full[(1, 0)] < pi[(1, 0)]
    assert max(allocate(pi, e, 'full', rho=0, cap=.4).values()) <= .4 + 1e-9
    plan = paste_plan(full, 4, 5)
    assert len(plan) == 4 and all(len(x) == 5 for x in plan)


def test_err_method_prefers_high_error_objects():
    import numpy as np
    from src.region_scfrs import Params, make_candidates, select_global
    p = Params(size=64, stride=32, max_per_image=1)
    # two clusters: 3 objects with e=0.1 (left) vs 2 objects with e=0.9 (right)
    boxes = [[5, 5, 6, 6], [15, 5, 6, 6], [25, 5, 6, 6], [200, 5, 6, 6], [210, 5, 6, 6]]
    ic = make_candidates(1, boxes, [4, 4, 4, 1, 1], 256, 64, p)
    ic.errw = np.array([0.1, 0.1, 0.1, 0.9, 0.9])
    picked = select_global([ic], 1, 'err', p)
    j = picked[0][1]
    assert ic.inside[j][3] and ic.inside[j][4] and not ic.inside[j][0]
    dens = make_candidates(1, boxes, [4, 4, 4, 1, 1], 256, 64, p)
    j2 = select_global([dens], 1, 'density', p)[0][1]
    assert dens.inside[j2][:3].all()
