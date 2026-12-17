"""RFLA (Gaussian Receptive Field based Label Assignment) for MMDetection 3.3.

Paper basis:
  - Xu et al., "RFLA: Gaussian Receptive Field based Label Assignment for Tiny Object Detection",
    ECCV 2022 (arXiv:2208.08738, Chasel-Tsui/mmdet-rfla).

Models each FPN prior as a 2D Gaussian Effective Receptive Field (ERF) and each GT box as a 2D
Gaussian, measures scale-invariant similarity via Kullback-Leibler Divergence:
    RFD = 1 / (1 + KLD(N_gt || N_erf))
and runs two-stage Hierarchical Label Assignment (HLA):
  - Stage 1: ERF radius = fraction * prior_size (default 0.5), assign top-k1 priors per GT
             (above min_pos_rfd) with highest-RFD tie-breaking across GTs.
  - Stage 2: Decay ERF radius by `decay` (default 0.5) and rescue GTs with < topk positives by
             assigning top-k2 additional priors, preventing tiny-object positive starvation.
"""
from typing import List, Optional

import torch
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.models.task_modules.assigners.assign_result import AssignResult
from mmdet.models.task_modules.assigners.base_assigner import BaseAssigner
from mmdet.registry import TASK_UTILS
from mmdet.structures.bbox import bbox_overlaps


def _kld_rfd(priors: Tensor, gt_bboxes: Tensor, erf_scale: float = 0.5, chunk: int = 256) -> Tensor:
    """Compute RFD = 1 / (1 + KLD(N_gt || N_erf)) between priors (M, 4) and gt_bboxes (N, 4)."""
    px = (priors[:, 0] + priors[:, 2]) * 0.5
    py = (priors[:, 1] + priors[:, 3]) * 0.5
    pw = (priors[:, 2] - priors[:, 0]).clamp(min=1e-2) * erf_scale
    ph = (priors[:, 3] - priors[:, 1]).clamp(min=1e-2) * erf_scale

    gx = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) * 0.5
    gy = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) * 0.5
    gw = (gt_bboxes[:, 2] - gt_bboxes[:, 0]).clamp(min=1e-2)
    gh = (gt_bboxes[:, 3] - gt_bboxes[:, 1]).clamp(min=1e-2)

    pw2 = pw.pow(2)[:, None]
    ph2 = ph.pow(2)[:, None]
    log_pw = pw.log()[:, None]
    log_ph = ph.log()[:, None]

    out = priors.new_empty((priors.size(0), gt_bboxes.size(0)), dtype=torch.float32)
    for start in range(0, gt_bboxes.size(0), chunk):
        end = min(start + chunk, gt_bboxes.size(0))
        dx2 = (px[:, None] - gx[None, start:end]).pow(2)
        dy2 = (py[:, None] - gy[None, start:end]).pow(2)
        gw_c = gw[None, start:end]
        gh_c = gh[None, start:end]
        kld = 0.5 * (
            4.0 * dx2 / pw2
            + 4.0 * dy2 / ph2
            + gw_c.pow(2) / pw2
            + gh_c.pow(2) / ph2
            + 2.0 * (log_pw - gw_c.log())
            + 2.0 * (log_ph - gh_c.log())
            - 2.0
        )
        out[:, start:end] = 1.0 / (1.0 + kld.clamp(min=0.0))
    return out


@TASK_UTILS.register_module()
class RFLAAssigner(BaseAssigner):

    def __init__(
        self,
        topk: int = 3,
        topk2: int = 1,
        fraction: float = 0.5,
        decay: float = 0.5,
        min_pos_rfd: float = 0.1,
        ignore_iof_thr: float = -1.0,
    ) -> None:
        self.topk = int(topk)
        self.topk2 = int(topk2)
        self.fraction = float(fraction)
        self.decay = float(decay)
        self.min_pos_rfd = float(min_pos_rfd)
        self.ignore_iof_thr = float(ignore_iof_thr)

    def assign(
        self,
        pred_instances: InstanceData,
        num_level_priors: List[int],
        gt_instances: InstanceData,
        gt_instances_ignore: Optional[InstanceData] = None,
    ) -> AssignResult:
        priors = pred_instances.priors[:, :4].float()
        gt_bboxes = gt_instances.bboxes.float()
        gt_labels = gt_instances.labels
        num_priors = priors.size(0)
        num_gt = gt_bboxes.size(0)

        assigned_gt_inds = priors.new_full((num_priors,), 0, dtype=torch.long)
        max_overlaps = priors.new_zeros((num_priors,), dtype=torch.float32)

        if num_gt == 0 or num_priors == 0:
            if num_gt == 0:
                assigned_gt_inds[:] = 0
            assigned_labels = priors.new_full((num_priors,), -1, dtype=torch.long)
            return AssignResult(num_gt, assigned_gt_inds, max_overlaps, labels=assigned_labels)

        # Stage 1: Gaussian ERF KLD similarity and top-k1 per GT
        rfd1 = _kld_rfd(priors, gt_bboxes, erf_scale=self.fraction)
        k1 = min(self.topk, num_priors)
        _, topk_inds1 = rfd1.topk(k1, dim=0, largest=True)

        is_pos = torch.zeros_like(rfd1, dtype=torch.bool)
        is_pos.scatter_(0, topk_inds1, True)
        is_pos &= (rfd1 >= self.min_pos_rfd)

        # Resolve conflicts across GTs by keeping highest RFD per prior
        rfd_pos = torch.where(is_pos, rfd1, rfd1.new_full((), -1.0))
        best_rfd, best_gt = rfd_pos.max(dim=1)
        pos_mask = best_rfd > 0.0
        assigned_gt_inds[pos_mask] = best_gt[pos_mask] + 1
        max_overlaps[pos_mask] = best_rfd[pos_mask]

        # Stage 2 (HLA rescue): decay ERF radius for GTs with fewer than topk positives
        if self.topk2 > 0:
            pos_counts = torch.bincount(assigned_gt_inds[pos_mask] - 1, minlength=num_gt) if pos_mask.any() else torch.zeros(num_gt, device=priors.device, dtype=torch.long)
            starved_gts = (pos_counts < self.topk).nonzero(as_tuple=False).squeeze(1)
            if starved_gts.numel() > 0:
                rfd2 = _kld_rfd(priors, gt_bboxes[starved_gts], erf_scale=self.fraction * self.decay)
                # Only consider currently unassigned priors so Stage 1 high-quality matches remain intact
                rfd2[pos_mask, :] = -1.0
                k2 = min(self.topk2, num_priors)
                top2_vals, top2_inds = rfd2.topk(k2, dim=0, largest=True)
                is_pos2 = torch.zeros_like(rfd2, dtype=torch.bool)
                is_pos2.scatter_(0, top2_inds, True)
                is_pos2 &= (rfd2 > 0.0)
                rfd2_pos = torch.where(is_pos2, rfd2, rfd2.new_full((), -1.0))
                best_rfd2, best_sub_gt = rfd2_pos.max(dim=1)
                rescue_mask = best_rfd2 > 0.0
                if rescue_mask.any():
                    assigned_gt_inds[rescue_mask] = starved_gts[best_sub_gt[rescue_mask]] + 1
                    max_overlaps[rescue_mask] = best_rfd2[rescue_mask]

        # Optional ignore regions (iscrowd=1)
        if self.ignore_iof_thr > 0 and gt_instances_ignore is not None and len(gt_instances_ignore.bboxes) > 0:
            ignore_overlaps = bbox_overlaps(priors, gt_instances_ignore.bboxes.float(), mode='iof')
            ignore_max, _ = ignore_overlaps.max(dim=1)
            ignore_mask = (ignore_max > self.ignore_iof_thr) & (assigned_gt_inds == 0)
            assigned_gt_inds[ignore_mask] = -1

        assigned_labels = priors.new_full((num_priors,), -1, dtype=torch.long)
        pos_final = assigned_gt_inds > 0
        if pos_final.any():
            assigned_labels[pos_final] = gt_labels[assigned_gt_inds[pos_final] - 1]

        return AssignResult(num_gt, assigned_gt_inds, max_overlaps, labels=assigned_labels)
