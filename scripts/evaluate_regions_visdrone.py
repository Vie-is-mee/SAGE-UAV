"""Evaluate region-selection geometry on real VisDrone COCO TRAIN annotations.

This script DOES NOT train a detector. Do not use val/test labels to design policies.
"""
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.region_sampler import Box,select_regions,coverage_metrics

a=argparse.ArgumentParser()
a.add_argument('--coco',required=True,help='COCO train annotation JSON')
a.add_argument('--out',default='results/real_annotation_coverage')
a.add_argument('--seed',type=int,default=2026)
a.add_argument('--max-images',type=int,default=100)
a.add_argument('--patch-size',type=int,default=256)
a.add_argument('--budget',type=int,default=4)
args=a.parse_args()
if not ('train' in Path(args.coco).stem.lower()):
    raise ValueError('This research selection analysis must use TRAIN annotations, not validation/test')
data=json.loads(Path(args.coco).read_text(encoding='utf-8'))
ann=defaultdict(list)
for z in data['annotations']:
    if z.get('iscrowd',0):continue
    bb=z['bbox'];ann[z['image_id']].append(Box(*bb,z['category_id']))
images=sorted(data['images'],key=lambda v:v['file_name'])[:args.max_images]
rows=[];skipped=0
for i,im in enumerate(images):
    if im['width']<args.patch_size or im['height']<args.patch_size:
        skipped+=1;continue
    boxes=ann.get(im['id'],[])
    if not boxes:skipped+=1;continue
    for method in ('random','density','adaptive'):
        regions=select_regions(boxes,im['width'],im['height'],args.budget,args.patch_size,method,args.seed+i)
        rows.append(dict(image=im['file_name'],method=method,**coverage_metrics(boxes,regions)))
out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
if not rows:raise ValueError('No usable images; check annotation schema and crop size')
with (out/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
fields=['coverage','tiny_coverage','class_coverage']
summary={}
for method in ('random','density','adaptive'):
    records=[r for r in rows if r['method']==method]
    summary[method]={k:{'mean':round(mean(r[k] for r in records),4),
                         'sd':round(stdev(r[k] for r in records),4) if len(records)>1 else 0}
                     for k in fields}
report={'source':str(Path(args.coco).resolve()),'mode':'real train annotation geometry only; NOT detector AP',
        'usable_images':len({z['image'] for z in rows}), 'skipped_images':skipped,
        'seed':args.seed,'patch_size':args.patch_size,'budget':args.budget,'tiny_limit_max_side_px':12,
        'summary':summary}
(out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))
