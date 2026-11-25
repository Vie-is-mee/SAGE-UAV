"""Normalized Gaussian Wasserstein Distance (NWD) as an MMDetection iou_calculator.

Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny Object Detection", arXiv 2110.13389.
A box (cx, cy, w, h) is modelled as N([cx, cy], diag(w^2/4, h^2/4)); the 2-Wasserstein distance between two such
Gaussians is  W2^2 = (cx1-cx2)^2 + (cy1-cy2)^2 + ((w1-w2)^2 + (h1-h2)^2) / 4,  and NWD = exp(-sqrt(W2^2) / C).
Unlike IoU it changes smoothly with a few pixels of offset on tiny boxes and is non-zero for non-overlapping boxes.

Used only inside the ATSS assigner (train_cfg.assigner.iou_calculator); loss, quality target and NMS keep IoU.
C is the mean absolute object size at training resolution (28 px for VisDrone train at 1333x800, see docs).
"""
import torch

try:
    from mmdet.registry import TASK_UTILS
except ImportError:  # allow CPU unit tests without mmdet
    TASK_UTILS = None


def bbox_nwd(bboxes1, bboxes2, constant=28.0, is_aligned=False, eps=1e-6):
    """bboxes in (x1, y1, x2, y2); returns [N, M] (or [N] if aligned) NWD in (0, 1]."""
    b1, b2 = bboxes1[..., :4].float(), bboxes2[..., :4].float()
    c1 = (b1[..., :2] + b1[..., 2:]) / 2
    c2 = (b2[..., :2] + b2[..., 2:]) / 2
    wh1 = (b1[..., 2:] - b1[..., :2]).clamp(min=eps)
    wh2 = (b2[..., 2:] - b2[..., :2]).clamp(min=eps)
    if not is_aligned:
        c1, wh1 = c1[..., :, None, :], wh1[..., :, None, :]
        c2, wh2 = c2[..., None, :, :], wh2[..., None, :, :]
    w2 = ((c1 - c2) ** 2).sum(-1) + ((wh1 - wh2) ** 2).sum(-1) / 4
    return torch.exp(-torch.sqrt(w2 + eps) / constant)


class NWDOverlaps2D:
    """Drop-in for BboxOverlaps2D in assigners: same call signature, returns NWD instead of IoU."""

    def __init__(self, constant=28.0):
        self.constant = float(constant)

    def __call__(self, bboxes1, bboxes2, mode='iou', is_aligned=False):
        if bboxes1.size(0) == 0 or bboxes2.size(0) == 0:
            shape = (bboxes1.size(0),) if is_aligned else (bboxes1.size(0), bboxes2.size(0))
            return bboxes1.new_zeros(shape)
        return bbox_nwd(bboxes1, bboxes2, self.constant, is_aligned).to(bboxes1.dtype)

    def __repr__(self):
        return f'{self.__class__.__name__}(constant={self.constant})'


if TASK_UTILS is not None:
    TASK_UTILS.register_module(module=NWDOverlaps2D)
