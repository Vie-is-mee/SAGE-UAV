"""Write an MMDetection 3.3 GFL-R50-FPN config for VisDrone (runs inside the mmdet venv).

Base: official configs/gfl/gfl_r50_fpn_1x_coco.py shipped in the mmdet wheel (.mim).
Only dataset paths, num_classes, LR (linear scaling from 0.01 @ 16 images), schedule,
seed and checkpointing are changed. Test-time settings (1333x800, max_per_img=100)
are kept at MMDetection defaults so the baseline is comparable to published GFL setups.
"""
import argparse
import os

import mmdet

ap = argparse.ArgumentParser()
for k in ('out', 'train-ann', 'train-img', 'val-ann', 'val-img'):
    ap.add_argument('--' + k, required=True)
ap.add_argument('--epochs', type=int, default=12)
ap.add_argument('--max-iters', type=int, default=0)
ap.add_argument('--val-interval', type=int, default=0)
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--lr-per-img', type=float, default=0.01 / 16)
ap.add_argument('--seed', type=int, default=2026)
ap.add_argument('--gpus', type=int, default=1)
ap.add_argument('--load-from', default='')
ap.add_argument('--test-ann', default='')
ap.add_argument('--test-img', default='')
ap.add_argument('--outfile-prefix', default='')
ap.add_argument('--assigner-iou', default='iou', choices=['iou', 'nwd'])
ap.add_argument('--nwd-c', type=float, default=28.0)
ap.add_argument('--neck', default='p3', choices=['p3', 'p2'], help='V2: p2 adds stride-4 level (FPN start_level=0, 6 outs)')
ap.add_argument('--tv2-schedule', default='', help='Path to exact-batch TV2 schedule.json')
a = ap.parse_args()
train_anns, train_imgs = a.train_ann.split(','), a.train_img.split(',')
assert len(train_anns) == len(train_imgs), 'one image dir per train annotation file'

base = os.path.join(os.path.dirname(mmdet.__file__), '.mim', 'configs', 'gfl', 'gfl_r50_fpn_1x_coco.py')
assert os.path.isfile(base), base
n_gpu = max(1, a.gpus)
lr = a.lr_per_img * a.batch * n_gpu
workers = a.workers if a.gpus > 0 else 0

lines = [
    f"_base_ = {base!r}",
    "classes = ('pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor')",
    "metainfo = dict(classes=classes)",
    "model = dict(bbox_head=dict(num_classes=10))",
    "train_pipeline = [dict(type='LoadImageFromFile'), dict(type='LoadAnnotations', with_bbox=True),",
    "    dict(type='Resize', scale=(1333, 800), keep_ratio=True), dict(type='RandomFlip', prob=0.5),",
    "    dict(type='PackDetInputs')]",
    "_train_sets = [" + ", ".join(
        f"dict(type='CocoDataset', data_root='', ann_file={x!r}, data_prefix=dict(img={y.rstrip('/') + '/'!r}), "
        "metainfo=metainfo, filter_cfg=dict(filter_empty_gt=True, min_size=0), pipeline=train_pipeline)"
        for x, y in zip(train_anns, train_imgs)) + "]",
    f"train_dataloader = dict(batch_size={a.batch}, num_workers={workers}, persistent_workers={workers > 0},",
    "    dataset=_train_sets[0] if len(_train_sets) == 1 else dict(_delete_=True, type='ConcatDataset', datasets=_train_sets))",
    f"val_dataloader = dict(batch_size=1, num_workers={workers}, persistent_workers={workers > 0},",
    f"    dataset=dict(data_root='', ann_file={a.val_ann!r}, data_prefix=dict(img={a.val_img.rstrip('/') + '/'!r}),",
    "                 metainfo=metainfo))",
    f"test_dataloader = dict(batch_size=1, num_workers={workers}, persistent_workers={workers > 0},",
    f"    dataset=dict(data_root='', ann_file={(a.test_ann or a.val_ann)!r},",
    f"                 data_prefix=dict(img={(a.test_img or a.val_img).rstrip('/') + '/'!r}), metainfo=metainfo))",
    f"val_evaluator = dict(type='CocoMetric', ann_file={a.val_ann!r}, metric='bbox', classwise=True)",
    f"test_evaluator = dict(type='CocoMetric', ann_file={(a.test_ann or a.val_ann)!r}, metric='bbox', classwise=True"
    + (f", outfile_prefix={a.outfile_prefix!r})" if a.outfile_prefix else ")"),
    f"optim_wrapper = dict(optimizer=dict(lr={lr!r}))",
    f"randomness = dict(seed={a.seed}, deterministic=False)",
    f"load_from = {a.load_from or None!r}",
]
if a.neck == 'p2':  # V2 C4: FPN from C2, strides 4..128; GFL loss/ATSS unchanged
    lines += ["model.update(neck=dict(start_level=0, num_outs=6), "
              "bbox_head=dict(num_classes=10, anchor_generator=dict(strides=[4, 8, 16, 32, 64, 128])))"]
if a.assigner_iou == 'nwd':  # NWD only in the ATSS assigner; loss/quality/NMS keep IoU
    lines += ["custom_imports = dict(imports=['src.nwd_overlaps'], allow_failed_imports=False)",
              f"model.update(train_cfg=dict(assigner=dict(type='ATSSAssigner', topk=9, "
              f"iou_calculator=dict(type='NWDOverlaps2D', constant={a.nwd_c}))))"]
if a.max_iters > 0:
    T = a.max_iters
    vi = a.val_interval or T
    warm = max(1, min(500, T // 10))  # same shape as the 1x schedule: warmup, x0.1 at 8/12 and 11/12
    lines += [
        "train_dataloader.update(sampler=dict(type='InfiniteSampler', shuffle=True))",
        f"train_cfg = dict(_delete_=True, type='IterBasedTrainLoop', max_iters={T}, val_interval={vi})",
        "param_scheduler = [",
        f"    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end={warm}),",
        f"    dict(type='MultiStepLR', by_epoch=False, begin=0, end={T}, milestones=[{round(T * 8 / 12)}, {round(T * 11 / 12)}], gamma=0.1)]",
        f"default_hooks = dict(checkpoint=dict(by_epoch=False, interval={vi}, max_keep_ckpts=1),",
        "                     logger=dict(interval=20))",
        "log_processor = dict(by_epoch=False)",
    ]
else:
    E = a.epochs
    vi = a.val_interval or E
    m1, m2 = round(E * 8 / 12), round(E * 11 / 12)
    lines += [
        f"train_cfg = dict(max_epochs={E}, val_interval={vi})",
        "param_scheduler = [",
        "    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),",
        f"    dict(type='MultiStepLR', begin=0, end={E}, by_epoch=True, milestones=[{m1}, {m2}], gamma=0.1)]",
        "default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=1), logger=dict(interval=50))",
    ]
if a.tv2_schedule:
    if a.max_iters <= 0 or len(train_anns) != 2:
        raise ValueError('TV2 requires --max-iters>0 and exactly two datasets: TRAIN-FIT, SYNTHETIC')
    # Global batch in schedule must be batch-per-GPU multiplied by world size.
    # Disable aspect-ratio batch sampler: it can reorder the exact precomputed batch.
    tv2_imports = ['src.sage_uav.tv2_mmengine']
    if a.assigner_iou == 'nwd':
        tv2_imports.insert(0, 'src.nwd_overlaps')
    lines += [
        f"custom_imports = dict(imports={tv2_imports!r}, allow_failed_imports=False)",
        "train_dataloader.update(sampler=dict(_delete_=True, type='TV2ScheduleSampler', "
        + f"schedule_path={a.tv2_schedule!r}, local_batch_size={a.batch}), batch_sampler=None)",
    ]

with open(a.out, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print(open(a.out).read())
