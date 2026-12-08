"""CPU checks for sliced inference geometry and the maxDets evaluator (no mmdet needed)."""
import json
import os
import tempfile

import pytest

from src.sliced_infer import keep_mask_internal_edge, slice_windows


def test_slice_windows_cover_and_overlap():
    w, h = 1360, 765
    wins = slice_windows(w, h, grid=2, overlap=0.2)
    assert len(wins) == 4
    assert min(x0 for x0, _, _, _ in wins) == 0 and max(x1 for _, _, x1, _ in wins) == w
    assert min(y0 for _, y0, _, _ in wins) == 0 and max(y1 for _, _, _, y1 in wins) == h
    (ax0, _, ax1, _), (bx0, _, bx1, _) = wins[0], wins[1]
    assert (ax1 - bx0) / (ax1 - ax0) >= 0.2 - 1e-6  # horizontal overlap at least 20 %
    assert slice_windows(w, h, grid=1) == [(0, 0, w, h)]


def test_internal_edge_filter():
    torch = pytest.importorskip('torch')
    w, h = 1000, 800
    win = (0, 0, 556, 445)  # top-left slice: right and bottom edges are internal
    boxes = torch.tensor([[0., 0., 20., 20.],        # touches image border only -> keep
                          [540., 100., 556., 120.],  # touches internal right edge -> drop
                          [100., 430., 120., 445.],  # touches internal bottom edge -> drop
                          [200., 200., 230., 230.]])  # interior -> keep
    assert keep_mask_internal_edge(boxes, win, w, h).tolist() == [True, False, False, True]


def _gt(n):
    anns = [{'id': i + 1, 'image_id': 1, 'category_id': 1, 'bbox': [i * 10.0, 0.0, 8.0, 8.0], 'area': 64.0,
             'iscrowd': 0} for i in range(n)]
    return {'images': [{'id': 1, 'width': 2000, 'height': 100}], 'annotations': anns,
            'categories': [{'id': 1, 'name': 'car'}]}


def test_maxdets_cap_changes_recall():
    pytest.importorskip('pycocotools')
    from src.eval_maxdets import cap_per_image, evaluate
    n = 150
    with tempfile.TemporaryDirectory() as d:
        ann = os.path.join(d, 'gt.json')
        with open(ann, 'w') as f:
            json.dump(_gt(n), f)
        dets = [{'image_id': 1, 'category_id': 1, 'bbox': [i * 10.0, 0.0, 8.0, 8.0], 'score': 1 - i / 1000}
                for i in range(n)]
        assert len(cap_per_image(dets, 100)) == 100
        r100, r500 = evaluate(ann, dets, 100), evaluate(ann, dets, 500)
    assert abs(r100['ARmax'] - 100 * 100 / n) < 0.5  # only 100 of 150 objects can be found
    assert r500['ARmax'] > 99.0 and r500['mAP'] > r100['mAP']


def test_size_gated_merge_takes_each_source_in_its_size_range():
    from src.size_gated_merge import gate
    full = [{'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 100, 100], 'score': 0.9},   # large: kept
            {'image_id': 1, 'category_id': 1, 'bbox': [300, 300, 10, 10], 'score': 0.8}]  # small: dropped
    sliced = [{'image_id': 1, 'category_id': 1, 'bbox': [0, 0, 60, 100], 'score': 0.95},  # large truncated: dropped
              {'image_id': 1, 'category_id': 1, 'bbox': [301, 301, 10, 10], 'score': 0.7},  # small: kept
              {'image_id': 1, 'category_id': 1, 'bbox': [302, 301, 10, 10], 'score': 0.6}]  # duplicate: NMS
    out = gate(full, sliced, 32)
    assert sorted(d['score'] for d in out) == [0.7, 0.9]


def test_tile_labels_clip_and_crowd():
    from src.tiles import tile_labels
    anns = [dict(bbox=[10, 10, 20, 20], category_id=4),        # fully inside -> positive
            dict(bbox=[90, 10, 20, 20], category_id=4),        # half visible (x 90..100) -> 0.5 -> positive, clipped
            dict(bbox=[95, 10, 20, 20], category_id=1),        # 25 % visible -> crowd
            dict(bbox=[200, 200, 5, 5], category_id=2),        # outside -> dropped
            dict(bbox=[0, 0, 50, 50], category_id=1, iscrowd=1)]  # existing crowd stays crowd
    out = tile_labels(anns, (0, 0, 100, 100))
    assert out[0] == ([10, 10, 20, 20], 4, 0)
    assert out[1] == ([90, 10, 10, 20], 4, 0)
    assert out[2][2] == 1 and out[3][2] == 1 and len(out) == 4


def test_tiles_build_matches_test_windows(tmp_path):
    import json
    from PIL import Image
    from src.tiles import build
    from src.sliced_infer import slice_windows
    Image.new('RGB', (200, 100)).save(tmp_path / 'a.jpg')
    json.dump(dict(images=[dict(id=1, file_name='a.jpg', width=200, height=100)],
                   annotations=[dict(id=1, image_id=1, bbox=[x, y, 4, 4], category_id=1, iscrowd=0)
                                for x in (5, 150) for y in (5, 80)],
                   categories=[dict(id=1, name='pedestrian')]), open(tmp_path / 'ann.json', 'w'))
    st = build([tmp_path / 'ann.json'], tmp_path, tmp_path / 'out', workers=1)
    d = json.loads((tmp_path / 'out' / 'instances.json').read_text())
    assert st['tiles'] == 1 and tuple(d['images'][0]['window']) in slice_windows(200, 100)
    w = d['images'][0]
    with Image.open(tmp_path / 'out' / 'images' / w['file_name']) as im:
        assert im.size == (w['width'], w['height'])
    assert st == build([tmp_path / 'ann.json'], tmp_path, tmp_path / 'out2', workers=1)  # seeded


def test_tile_labels_naive_policy_and_sage_selection(tmp_path):
    from PIL import Image
    from src.tiles import build, tile_labels
    anns = [dict(bbox=[10, 10, 20, 20], category_id=4),   # fully inside -> positive
            dict(bbox=[95, 10, 20, 20], category_id=1)]   # 25% visible -> positive under naive(0.1), dropped under naive(0.5)
    assert len(tile_labels(anns, (0, 0, 100, 100), min_vis=0.1, cut_policy='naive')) == 2
    assert all(c == 0 for _, _, c in tile_labels(anns, (0, 0, 100, 100), min_vis=0.1, cut_policy='naive'))
    assert len(tile_labels(anns, (0, 0, 100, 100), min_vis=0.5, cut_policy='naive')) == 1

    # SAGE selection should deterministically prefer the bottom-right tile packed with high-error tiny objects
    Image.new('RGB', (200, 100)).save(tmp_path / 'img.jpg')
    gt = dict(images=[dict(id=1, file_name='img.jpg', width=200, height=100)],
              annotations=[dict(id=1, image_id=1, bbox=[10, 10, 20, 20], category_id=4, iscrowd=0),  # easy car top-left
                           dict(id=2, image_id=1, bbox=[150, 70, 6, 6], category_id=3, iscrowd=0),   # hard tiny bicycle BR
                           dict(id=3, image_id=1, bbox=[160, 75, 6, 6], category_id=3, iscrowd=0)],
              categories=[dict(id=i, name=f'c{i}') for i in range(1, 11)])
    (tmp_path / 'ann.json').write_text(json.dumps(gt))
    (tmp_path / 'err.json').write_text(json.dumps({'e_bar': 0.5, 'e_smoothed': {'4_2': 0.1, '3_0': 0.98}}))
    st = build([tmp_path / 'ann.json'], tmp_path, tmp_path / 'sage_out', workers=1,
               select='sage', errors_path=str(tmp_path / 'err.json'), rho=0.0)
    d = json.loads((tmp_path / 'sage_out' / 'instances.json').read_text())
    assert st['tiles'] == 1 and st['sage_guided'] == 1 and d['images'][0]['window'][0] > 0

    # Density selection should pick the window with the most positives (3 easy cars top-left vs 2 hard tiny BR)
    gt2 = dict(images=[dict(id=1, file_name='img.jpg', width=200, height=100)],
               annotations=[dict(id=1, image_id=1, bbox=[5, 5, 20, 20], category_id=4, iscrowd=0),
                            dict(id=2, image_id=1, bbox=[30, 5, 20, 20], category_id=4, iscrowd=0),
                            dict(id=3, image_id=1, bbox=[55, 5, 20, 20], category_id=4, iscrowd=0),
                            dict(id=4, image_id=1, bbox=[150, 70, 6, 6], category_id=3, iscrowd=0),
                            dict(id=5, image_id=1, bbox=[160, 75, 6, 6], category_id=3, iscrowd=0)],
               categories=[dict(id=i, name=f'c{i}') for i in range(1, 11)])
    (tmp_path / 'ann2.json').write_text(json.dumps(gt2))
    st_d = build([tmp_path / 'ann2.json'], tmp_path, tmp_path / 'dens_out', workers=1, select='density', rho=0.0)
    dd = json.loads((tmp_path / 'dens_out' / 'instances.json').read_text())
    st_s = build([tmp_path / 'ann2.json'], tmp_path, tmp_path / 'sage2_out', workers=1,
                 select='sage', errors_path=str(tmp_path / 'err.json'), rho=0.0)
    ds = json.loads((tmp_path / 'sage2_out' / 'instances.json').read_text())
    assert st_d['tiles'] == 1 and dd['images'][0]['window'][0] == 0
    assert st_s['tiles'] == 1 and ds['images'][0]['window'][0] > 0


def test_edge_filter_disable_and_nmm_wbf_merge():
    import numpy as np
    from src.sliced_infer import merge_detections_np
    boxes = np.array([[10., 10., 30., 30.], [12., 12., 32., 32.], [100., 100., 120., 120.]], dtype=np.float32)
    scores = np.array([0.9, 0.6, 0.8], dtype=np.float32)
    labels = np.array([0, 0, 0], dtype=np.int64)
    nb, ns, nl = merge_detections_np(boxes, scores, labels, merge_mode='nmm', iou_thr=0.5)
    assert len(nb) == 2 and nb[0].tolist() == [10., 10., 32., 32.] and abs(ns[0] - 0.9) < 1e-6
    wb, ws, wl = merge_detections_np(boxes, scores, labels, merge_mode='wbf', iou_thr=0.5)
    assert len(wb) == 2 and 10.5 < wb[0][0] < 11.5 and abs(ws[0] - 0.9) < 1e-6
    torch = pytest.importorskip('torch')
    tbox = torch.tensor([[540., 100., 556., 120.]])
    assert keep_mask_internal_edge(tbox, (0, 0, 556, 445), 1000, 800, margin=-1.0).tolist() == [True]
