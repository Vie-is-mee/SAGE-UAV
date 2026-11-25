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
