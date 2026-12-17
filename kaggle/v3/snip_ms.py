"""SNIP scale-valid training filter for MMDetection 3.3 multi-scale training.

Paper basis:
  - Singh & Davis, "An Analysis of Scale Invariance in Object Detection - SNIP", CVPR 2018.
  - Li et al., "Generalized Focal Loss", NeurIPS 2020 (multi-scale training).

Marks ground-truth boxes outside the valid resized pixel range as ignored (`gt_ignore_flags=True`)
so mismatched scales do not corrupt gradients (paired with `ATSSAssigner(ignore_iof_thr=0.5)` so
ignored boxes receive `label_weights=0` rather than false background penalties):
  - High-res (short_edge >= high_short_thr, e.g., 2000x1200): ignore oversized boxes sqrt(w*h) > high_max_scale.
  - Standard/Mid-res (1333x800, 1666x1000): keep all valid boxes (`low_min_scale=0.0` by default, since
    `IoF(tiny, 64x64 prior) < 0.02` cannot mask sub-8px boxes via `ignore_iof_thr=0.5`).
Never ignores every valid box in an image.
"""
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class SNIPScaleFilter(BaseTransform):

    def __init__(
        self,
        high_short_thr: int = 1100,
        high_max_scale: float = 240.0,
        low_short_thr: int = 850,
        low_min_scale: float = 0.0,
    ) -> None:
        self.high_short_thr = int(high_short_thr)
        self.high_max_scale = float(high_max_scale)
        self.low_short_thr = int(low_short_thr)
        self.low_min_scale = float(low_min_scale)

    def transform(self, results: dict) -> dict:
        if 'gt_bboxes' not in results or 'gt_ignore_flags' not in results:
            return results
        gt_bboxes = results['gt_bboxes']
        if len(gt_bboxes) == 0:
            return results

        h, w = results['img_shape'][:2]
        short_edge = min(h, w)
        boxes = gt_bboxes.tensor.cpu().numpy() if hasattr(gt_bboxes, 'tensor') else np.asarray(gt_bboxes)
        bw = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
        bh = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        scales = np.sqrt(bw * bh)

        orig_ignore = np.asarray(results['gt_ignore_flags'], dtype=bool).copy()
        new_ignore = orig_ignore.copy()

        if short_edge >= self.high_short_thr:
            new_ignore |= (scales > self.high_max_scale)
        elif short_edge <= self.low_short_thr:
            new_ignore |= (scales < self.low_min_scale)

        # Safety guard: if filtering removes all valid boxes when >=1 existed, keep original flags
        if (~orig_ignore).any() and not (~new_ignore).any():
            return results

        results['gt_ignore_flags'] = new_ignore
        return results
