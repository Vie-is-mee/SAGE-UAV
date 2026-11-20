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
a = ap.parse_args()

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
    f"train_dataloader = dict(batch_size={a.batch}, num_workers={workers}, persistent_workers={workers > 0},",
    f"    dataset=dict(data_root='', ann_file={a.train_ann!r}, data_prefix=dict(img={a.train_img.rstrip('/') + '/'!r}),",
    "                 metainfo=metainfo, filter_cfg=dict(filter_empty_gt=True, min_size=0)))",
    f"val_dataloader = dict(batch_size=1, num_workers={workers}, persistent_workers={workers > 0},",
    f"    dataset=dict(data_root='', ann_file={a.val_ann!r}, data_prefix=dict(img={a.val_img.rstrip('/') + '/'!r}),",
    "                 metainfo=metainfo))",
    "test_dataloader = val_dataloader",
    f"val_evaluator = dict(type='CocoMetric', ann_file={a.val_ann!r}, metric='bbox', classwise=True)",
    "test_evaluator = val_evaluator",
    f"optim_wrapper = dict(optimizer=dict(lr={lr!r}))",
    f"randomness = dict(seed={a.seed}, deterministic=False)",
    f"load_from = {a.load_from or None!r}",
]
if a.max_iters > 0:
    T = a.max_iters
    vi = a.val_interval or T
    warm = max(1, min(500, T // 10))
    lines += [
        "train_dataloader.update(sampler=dict(type='InfiniteSampler', shuffle=True))",
        f"train_cfg = dict(_delete_=True, type='IterBasedTrainLoop', max_iters={T}, val_interval={vi})",
        "param_scheduler = [",
        f"    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end={warm}),",
        f"    dict(type='MultiStepLR', by_epoch=False, begin=0, end={T}, milestones=[{int(T * 0.75)}], gamma=0.1)]",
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
with open(a.out, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print(open(a.out).read())
