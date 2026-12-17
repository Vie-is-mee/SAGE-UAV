"""GFLv2 Head (Distribution-Guided Quality Predictor, DGQP) for MMDetection 3.3.

Paper basis:
  - Li et al., "Generalized Focal Loss V2: Learning Reliable Localization Quality Estimation
    for Dense Object Detection", CVPR 2021 (Eq. 3-4, reg_topk=4, reg_channels=64, add_mean=True).

Inherits directly from MMDet 3.3 `GFLHead`, keeping identical backbone/conv/cls/reg parameter names
for exact warm-start compatibility from GFLv1 checkpoints (e.g., K09), while adding the lightweight
DGQP subnetwork `reg_conf` and computing joint probability score J = sigmoid(cls_logit) * I
with `QualityFocalLoss(..., activated=True)` evaluated cleanly outside fp16 autocast.
"""
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Scale
from mmengine.config import ConfigDict
from mmengine.model import normal_init
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.models.dense_heads.gfl_head import GFLHead
from mmdet.models.necks.fpn_carafe import FPN_CARAFE
from mmdet.models.utils import filter_scores_and_topk
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_overlaps


@MODELS.register_module()
class FPN_CARAFE_AMP(FPN_CARAFE):
    """Exact MMDet FPN_CARAFE with fp32-safe CARAFE CUDA reassembly under torch AMP.

    mmcv 2.1.0 `carafe_forward_cuda` only dispatches float32/float64 (not Half), so running
    `CARAFEPack` directly under `torch.cuda.amp.autocast(enabled=True)` raises RuntimeError.
    Wrapping only the top-down CARAFE upsample step in fp32 preserves exact ICCV 2019 CARAFE
    math and exact `FPN_CARAFE` parameter names while keeping the rest of training in AMP.
    """

    def forward(self, inputs):
        assert len(inputs) == len(self.in_channels)
        laterals = []
        for i, lateral_conv in enumerate(self.lateral_convs):
            if i <= self.backbone_end_level - self.start_level:
                inp = inputs[min(i + self.start_level, len(inputs) - 1)]
            else:
                inp = laterals[-1]
            laterals.append(lateral_conv(inp))

        for i in range(len(laterals) - 1, 0, -1):
            if self.upsample is not None:
                with torch.cuda.amp.autocast(enabled=False):
                    upsample_feat = self.upsample_modules[i - 1](laterals[i].float())
                upsample_feat = upsample_feat.to(laterals[i - 1].dtype)
            else:
                upsample_feat = laterals[i]
            laterals[i - 1] = self.tensor_add(laterals[i - 1], upsample_feat)

        return tuple(self.fpn_convs[i](laterals[i]) for i in range(len(self.fpn_convs)))


@MODELS.register_module()
class GFLv2Head(GFLHead):

    def __init__(
        self,
        *args,
        reg_topk: int = 4,
        reg_channels: int = 64,
        add_mean: bool = True,
        **kwargs,
    ) -> None:
        self.reg_topk = int(reg_topk)
        self.reg_channels = int(reg_channels)
        self.add_mean = bool(add_mean)
        self.total_dim = self.reg_topk + (1 if self.add_mean else 0)
        super().__init__(*args, **kwargs)
        assert getattr(self.loss_cls, 'activated', False) is True, (
            'GFLv2Head outputs activated joint probability J=C*I; set loss_cls.activated=True'
        )

    def _init_layers(self) -> None:
        super()._init_layers()
        self.reg_conf = nn.Sequential(
            nn.Conv2d(4 * self.total_dim, self.reg_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.reg_channels, 1, 1),
            nn.Sigmoid(),
        )
        # Warm-start-friendly init: initial quality I ~ sigmoid(2.0) ~= 0.88
        normal_init(self.reg_conf[0], std=0.01, bias=0.0)
        normal_init(self.reg_conf[2], std=0.01, bias=2.0)

    def init_weights(self) -> None:
        super().init_weights()
        normal_init(self.reg_conf[0], std=0.01, bias=0.0)
        normal_init(self.reg_conf[2], std=0.01, bias=2.0)

    def forward_single(self, x: Tensor, scale: Scale) -> Sequence[Tensor]:
        cls_feat = x
        reg_feat = x
        for cls_conv in self.cls_convs:
            cls_feat = cls_conv(cls_feat)
        for reg_conv in self.reg_convs:
            reg_feat = reg_conv(reg_feat)

        bbox_pred = scale(self.gfl_reg(reg_feat)).float()
        n, _, h, w = bbox_pred.size()
        prob = F.softmax(bbox_pred.reshape(n, 4, self.reg_max + 1, h, w), dim=2)
        prob_topk, _ = prob.topk(self.reg_topk, dim=2)
        if self.add_mean:
            stat = torch.cat([prob_topk, prob_topk.mean(dim=2, keepdim=True)], dim=2)
        else:
            stat = prob_topk
        with torch.cuda.amp.autocast(enabled=False):
            quality_score = self.reg_conf(stat.float().reshape(n, -1, h, w)).float()
        cls_logit = self.gfl_cls(cls_feat).float()
        cls_score = (cls_logit.sigmoid() * quality_score).clamp(min=1e-6, max=1.0 - 1e-6)
        return cls_score, bbox_pred

    def loss_by_feat_single(
        self,
        anchors: Tensor,
        cls_score: Tensor,
        bbox_pred: Tensor,
        labels: Tensor,
        label_weights: Tensor,
        bbox_targets: Tensor,
        stride: Tuple[int],
        avg_factor: int,
    ) -> tuple:
        assert stride[0] == stride[1], 'h stride is not equal to w stride!'
        anchors = anchors.reshape(-1, 4)
        cls_score = cls_score.permute(0, 2, 3, 1).reshape(-1, self.cls_out_channels)
        bbox_pred = bbox_pred.permute(0, 2, 3, 1).reshape(-1, 4 * (self.reg_max + 1))
        bbox_targets = bbox_targets.reshape(-1, 4)
        labels = labels.reshape(-1)
        label_weights = label_weights.reshape(-1)

        bg_class_ind = self.num_classes
        pos_inds = ((labels >= 0) & (labels < bg_class_ind)).nonzero().squeeze(1)
        score = label_weights.new_zeros(labels.shape)

        if len(pos_inds) > 0:
            pos_bbox_targets = bbox_targets[pos_inds]
            pos_bbox_pred = bbox_pred[pos_inds]
            pos_anchors = anchors[pos_inds]
            pos_anchor_centers = self.anchor_center(pos_anchors) / stride[0]

            # cls_score is ALREADY activated probability J = C * I (no extra sigmoid!)
            weight_targets = cls_score.detach().max(dim=1)[0][pos_inds]
            pos_bbox_pred_corners = self.integral(pos_bbox_pred)
            pos_decode_bbox_pred = self.bbox_coder.decode(pos_anchor_centers, pos_bbox_pred_corners)
            pos_decode_bbox_targets = pos_bbox_targets / stride[0]
            score[pos_inds] = bbox_overlaps(
                pos_decode_bbox_pred.detach(), pos_decode_bbox_targets, is_aligned=True
            )
            pred_corners = pos_bbox_pred.reshape(-1, self.reg_max + 1)
            target_corners = self.bbox_coder.encode(
                pos_anchor_centers, pos_decode_bbox_targets, self.reg_max
            ).reshape(-1)

            loss_bbox = self.loss_bbox(
                pos_decode_bbox_pred, pos_decode_bbox_targets, weight=weight_targets, avg_factor=1.0
            )
            loss_dfl = self.loss_dfl(
                pred_corners,
                target_corners,
                weight=weight_targets[:, None].expand(-1, 4).reshape(-1),
                avg_factor=4.0,
            )
        else:
            loss_bbox = bbox_pred.sum() * 0
            loss_dfl = bbox_pred.sum() * 0
            weight_targets = bbox_pred.new_tensor(0)

        # F.binary_cross_entropy inside QualityFocalLoss(activated=True) requires autocast disabled under AMP
        with torch.cuda.amp.autocast(enabled=False):
            loss_cls = self.loss_cls(
                cls_score.float().clamp(min=1e-6, max=1.0 - 1e-6),
                (labels, score.float()),
                weight=label_weights.float(),
                avg_factor=avg_factor,
            )
        return loss_cls, loss_bbox, loss_dfl, weight_targets.sum()

    def _predict_by_feat_single(
        self,
        cls_score_list: List[Tensor],
        bbox_pred_list: List[Tensor],
        score_factor_list: List[Tensor],
        mlvl_priors: List[Tensor],
        img_meta: dict,
        cfg: ConfigDict,
        rescale: bool = False,
        with_nms: bool = True,
    ) -> InstanceData:
        cfg = self.test_cfg if cfg is None else cfg
        img_shape = img_meta['img_shape']
        nms_pre = cfg.get('nms_pre', -1)

        mlvl_bboxes, mlvl_scores, mlvl_labels = [], [], []
        for cls_score, bbox_pred, stride, priors in zip(
            cls_score_list, bbox_pred_list, self.prior_generator.strides, mlvl_priors
        ):
            assert cls_score.size()[-2:] == bbox_pred.size()[-2:]
            assert stride[0] == stride[1]

            bbox_pred = bbox_pred.permute(1, 2, 0)
            bbox_pred = self.integral(bbox_pred) * stride[0]
            # cls_score is ALREADY activated probability J = C * I (no extra sigmoid!)
            scores = cls_score.permute(1, 2, 0).reshape(-1, self.cls_out_channels)

            results = filter_scores_and_topk(
                scores, cfg.score_thr, nms_pre, dict(bbox_pred=bbox_pred, priors=priors)
            )
            scores, labels, _, filtered = results
            bboxes = self.bbox_coder.decode(
                self.anchor_center(filtered['priors']), filtered['bbox_pred'], max_shape=img_shape
            )
            mlvl_bboxes.append(bboxes)
            mlvl_scores.append(scores)
            mlvl_labels.append(labels)

        results = InstanceData()
        results.bboxes = torch.cat(mlvl_bboxes)
        results.scores = torch.cat(mlvl_scores)
        results.labels = torch.cat(mlvl_labels)
        return self._bbox_post_process(
            results=results, cfg=cfg, rescale=rescale, with_nms=with_nms, img_meta=img_meta
        )
