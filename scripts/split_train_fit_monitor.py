"""Split a COCO TRAIN source into disjoint fit/monitor subsets for SAGE-③.

For video datasets, --group-regex is recommended to keep neighboring frames together.
The monitor subset must NOT be used to fit the checkpoint that produces its predictions.
"""
from __future__ import annotations
import argparse,json,re,random
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--coco-train',required=True)
p.add_argument('--out',default='data/train_split')
p.add_argument('--monitor-fraction',type=float,default=.15)
p.add_argument('--group-regex',default='',help='Regex with first capture group identifying source video/sequence')
p.add_argument('--seed',type=int,default=2026)
p.add_argument('--max-group-size',type=int,default=0,help='>0: groups larger than this always stay in FIT (keeps MONITOR representative)')
a=p.parse_args()
if not (0<a.monitor_fraction<.5):raise ValueError('monitor-fraction must be in (0,0.5)')
if any(s in str(Path(a.coco_train)).lower() for s in ('_val','_test','validation','test-dev')):
 raise ValueError('Only COCO TRAIN files may be split')
d=json.loads(Path(a.coco_train).read_text(encoding='utf-8'))
images=d['images'];rng=random.Random(a.seed)
if len(images)<3:raise ValueError('At least 3 images required for split')
groups={}
pattern=re.compile(a.group_regex) if a.group_regex else None
for im in images:
 name=str(im['file_name'])
 if pattern:
  m=pattern.search(name)
  if not m or m.lastindex is None:raise ValueError(f'Group pattern not matched: {name}')
  g=m.group(1)
 else:g=str(im['id'])
 groups.setdefault(g,[]).append(im)
if len(groups)<2:raise ValueError('Not enough distinct groups to make disjoint split')
keys=sorted(groups);rng.shuffle(keys)
target=max(1,round(len(images)*a.monitor_fraction));monitor=[]
for key in keys:
 if a.max_group_size and len(groups[key])>a.max_group_size:continue
 if len(monitor)<target and len(monitor)+len(groups[key])<len(images):
  monitor.extend(groups[key])
fit=[im for im in images if int(im['id']) not in {int(v['id']) for v in monitor}]
if not fit or not monitor:raise ValueError('Empty fit or monitor split')
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)

def subset(im_list):
 ids={int(x['id']) for x in im_list}
 return {**d,'images':im_list,'annotations':[an for an in d['annotations'] if int(an['image_id']) in ids]}
(out/'instances_train_fit.json').write_text(json.dumps(subset(fit)),encoding='utf-8')
(out/'instances_train_monitor.json').write_text(json.dumps(subset(monitor)),encoding='utf-8')
(out/'monitor_ids.txt').write_text(''.join(f"{v['id']}\n" for v in sorted(monitor,key=lambda x:int(x['id']))),encoding='utf-8')
meta={'train_fit_images':len(fit),'train_monitor_images':len(monitor),'groups':len(groups),
      'monitor_fraction_actual':round(len(monitor)/len(images),4),'seed':a.seed,
      'group_regex':a.group_regex or None,'max_group_size':a.max_group_size or None,'monitor_groups':len({g for g in groups if groups[g][0] in monitor}),
      'warning':('Random per-image split does not guarantee video-level isolation.'
                  if not pattern else 'Images grouped by provided regex; audit frame grouping manually.'),
      'critical':'Train detector on train_fit ONLY before predicting monitor. Do not mine official val/test.'}
(out/'manifest.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(meta,indent=2,ensure_ascii=False))
