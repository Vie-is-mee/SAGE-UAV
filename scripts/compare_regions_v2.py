"""Run SAGE-① ablations on COCO TRAIN annotations only, no GPU."""
import argparse,csv,json,sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.region_sampler import Box
from src.region_v2 import select_regions_v2,metrics_v2,METHODS

p=argparse.ArgumentParser()
p.add_argument('--coco',required=True,help='COCO TRAIN annotations only')
p.add_argument('--out',default='results/region_v2')
p.add_argument('--max-images',type=int,default=100)
p.add_argument('--budget',type=int,default=4)
p.add_argument('--size',type=int,default=256)
p.add_argument('--seed',type=int,default=2026)
a=p.parse_args()
if any(word in str(Path(a.coco)).lower() for word in ('_val','_test','validation','test-dev')):
 raise ValueError('Do not tune region policy on val/test annotations')
if a.max_images<1:raise ValueError('max-images must be >=1')
data=json.loads(Path(a.coco).read_text(encoding='utf-8'))
anns=defaultdict(list)
for ob in data['annotations']:
 bb=ob['bbox']
 if ob.get('iscrowd') or min(bb[2:])<=0 or ob.get('category_id',0)<=0:continue
 anns[ob['image_id']].append(Box(*bb,ob['category_id']))
rows=[];region_out=[];skipped=0
for k,im in enumerate(sorted(data['images'],key=lambda x:str(x['file_name']))[:a.max_images]):
 if im['width']<a.size or im['height']<a.size:
  skipped+=1;continue
 boxes=anns.get(im['id'],[])
 if not boxes:skipped+=1;continue
 for method in METHODS:
  regs=select_regions_v2(boxes,im['width'],im['height'],budget=a.budget,size=a.size,
                         method=method,seed=a.seed+k)
  rows.append({'image_id':im['id'],'method':method,**metrics_v2(boxes,regs)})
  region_out.extend({'source_image_id':im['id'],'image_id':im['id'],
                      'method':method,'x':r.x,'y':r.y,'width':r.size,'height':r.size,
                      'size':r.size,'source_split':'train','seed':a.seed+k,
                      'budget':a.budget,'category_stats':{str(c):sum(1 for b in boxes if b.category==c and r.contains(b)) for c in set(b.category for b in boxes)}}
                    for r in regs)
if not rows:raise ValueError('No usable images; check paths, labels and image size')
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
with (out/'per_image.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'selected_regions.json').write_text(json.dumps(region_out,indent=2),encoding='utf-8')
summary={m:{field:round(mean(r[field] for r in rows if r['method']==m),5)
            for field in ('coverage','tiny_coverage','class_coverage','mean_pairwise_iou','context_rate')}
         for m in METHODS}
report={'source':str(Path(a.coco).resolve()),'evidence_type':'GEOMETRY_ONLY_NOT_AP',
        'images':len({r['image_id'] for r in rows}),'skipped':skipped,'budget':a.budget,
        'size':a.size,'seed':a.seed,'methods':summary}
(out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))
