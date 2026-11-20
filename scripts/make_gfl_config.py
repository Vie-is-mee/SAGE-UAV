"""Write an MMDetection 3.x GFL config into a local MMDetection checkout."""
import argparse
from pathlib import Path

a=argparse.ArgumentParser();a.add_argument('--mmdet',required=True);a.add_argument('--dataset-root',required=True)
a.add_argument('--batch-size',type=int,default=2);a.add_argument('--epochs',type=int,default=12)
a.add_argument('--workers',type=int,default=2)
x=a.parse_args()
repo=Path(x.mmdet).expanduser().resolve();base=repo/'configs/gfl/gfl_r50_fpn_1x_coco.py'
if not base.exists():raise FileNotFoundError(f'Expected official GFL config at {base}')
root=Path(x.dataset_root).expanduser().resolve()
for split in ('train','val'):
    if not (root/'annotations'/f'instances_{split}.json').is_file():raise FileNotFoundError(f'Missing {split} COCO JSON')
    if not (root/'images'/split).is_dir():raise FileNotFoundError(f'Missing {split} images')
out=repo/'configs/custom/gfl_r50_visdrone.py';out.parent.mkdir(parents=True,exist_ok=True)
content='''# Generated experiment baseline. Dataset split remains untouched.
_base_ = '../gfl/gfl_r50_fpn_1x_coco.py'
classes = ('pedestrian','people','bicycle','car','van','truck',
           'tricycle','awning-tricycle','bus','motor')
metainfo = dict(classes=classes)
data_root = %r
model = dict(bbox_head=dict(num_classes=10))
train_dataloader = dict(batch_size=%d,num_workers=%d,
    dataset=dict(type='CocoDataset',data_root=data_root,
                 ann_file='annotations/instances_train.json',
                 data_prefix=dict(img='images/train/'),metainfo=metainfo))
val_dataloader = dict(batch_size=1,num_workers=%d,
    dataset=dict(type='CocoDataset',data_root=data_root,
                 ann_file='annotations/instances_val.json',
                 data_prefix=dict(img='images/val/'),metainfo=metainfo))
test_dataloader = val_dataloader
val_evaluator = dict(type='CocoMetric',ann_file=data_root+'annotations/instances_val.json',metric='bbox')
test_evaluator = val_evaluator
train_cfg = dict(type='EpochBasedTrainLoop',max_epochs=%d,val_interval=1)
# Scale learning rate from reference global batch 16. Do not assume exact paper parity.
auto_scale_lr = dict(enable=True,base_batch_size=16)
# Only backbone pretrained; detector head initialized for the 10 VisDrone categories.
load_from = None
''' %(str(root).rstrip('/')+'/',x.batch_size,x.workers,x.workers,x.epochs)
out.write_text(content,encoding='utf-8');print(f'Created {out}')
print('Training: python tools/train.py configs/custom/gfl_r50_visdrone.py --work-dir work_dirs/uavgen_e1')
print('Evaluation will use the validation split only. This is NOT yet a completed training run.')
