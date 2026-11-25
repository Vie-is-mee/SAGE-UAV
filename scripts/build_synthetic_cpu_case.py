"""Generate deterministic TEST FIXTURES (not VisDrone; not trained model outputs)."""
from __future__ import annotations
import json,random
from pathlib import Path
from PIL import Image,ImageDraw
from src.region_sampler import Box
from src.region_v2 import select_regions_v2

seed=2026;rng=random.Random(seed)
base=Path('data/synthetic_unit_case');base.mkdir(parents=True,exist_ok=True)
images=[];anns=[];pred=[];next_ann=1
for i in range(1,41):
    width=768;height=576
    images.append({'id':i,'width':width,'height':height,'file_name':f'SYNTHETIC_{i:03}.png'})
    objs=[]
    # Three scene patterns, intentionally imbalanced; not representative of VisDrone.
    for j in range(35):
        if j<13:
            x=rng.randint(15,270);y=rng.randint(20,270);w=rng.randint(20,40);h=rng.randint(20,40);category=1
        elif j<29:
            x=rng.randint(370,695);y=rng.randint(100,460);w=rng.randint(6,12);h=rng.randint(6,12);category=2+(j%3)
        else:
            x=rng.randint(20,700);y=rng.randint(300,500);w=rng.randint(9,16);h=rng.randint(9,16);category=5
        bbox=[x,y,w,h];a={'id':next_ann,'image_id':i,'category_id':category,'bbox':bbox,'iscrowd':0,'area':w*h}
        next_ann+=1;anns.append(a);objs.append(a)
        miss_probability=.58 if max(w,h)<=12 else (.32 if max(w,h)<=16 else .08)
        if rng.random()>=miss_probability:
            dx=rng.choice([-2,-1,0,1,2]);dy=rng.choice([-2,-1,0,1,2]);
            # Occasional wrong class to exercise classification error branch.
            pred.append({'image_id':i,'category_id':category if rng.random()>.09 else (category%5)+1,
                         'bbox':[max(0,x+dx),max(0,y+dy),w,h], 'score':round(rng.uniform(.65,.98),3)})
    if i==1:
        canvas=Image.new('RGB',(width,height),(248,250,252));draw=ImageDraw.Draw(canvas)
        for o in objs:
            x,y,w,h=o['bbox'];draw.rectangle((x,y,x+w,y+h),outline=(62,100,140),width=1)
        boxes=[Box(*a['bbox'],a['category_id']) for a in objs]
        for mode,rgb in [('density',(235,133,44)),('scale_context',(18,145,97))]:
            out=canvas.copy();d=ImageDraw.Draw(out)
            for r in select_regions_v2(boxes,width,height,budget=3,method=mode):
                d.rectangle([r.x,r.y,r.x+r.size,r.y+r.size],outline=rgb,width=5)
            d.rectangle([0,0,440,26],fill=(255,255,255))
            d.text((8,6),f'SYNTHETIC TEST IMAGE - {mode}',fill=(30,35,40))
            out.save(base/f'preview_{mode}.png')

coco={'images':images,'annotations':anns,'categories':[{'id':k,'name':f'synthetic_{k}'} for k in range(1,6)],
      'info':{'description':'SYNTHETIC CPU test fixture, NOT VisDrone, NOT real detector output'}}
(base/'coco_train_synthetic.json').write_text(json.dumps(coco,indent=1),encoding='utf-8')
(base/'predictions_synthetic.json').write_text(json.dumps(pred,indent=1),encoding='utf-8')
(base/'monitor_ids.txt').write_text(''.join(f'{i}\n' for i in range(1,41)),encoding='utf-8')
(base/'README.txt').write_text('SYNTHETIC: created by deterministic script; predictions simulated. Never cite as real VisDrone AP.\n',encoding='utf-8')
print({'synthetic_images':len(images),'annotations':len(anns),'synthetic_predictions':len(pred),'seed':seed})
