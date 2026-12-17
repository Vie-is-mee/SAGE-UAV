from pathlib import Path
import json,sys,collections
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from src.eval_maxdets import evaluate
import torch
from torchvision.ops import batched_nms
base=Path('I:/cs331_kaggle_out')
d=base/'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/infer'
g=base/'k01/data/annotations/instances_val.json'
ids={i['id'] for i in json.loads(g.read_bytes())['images']}
groups=collections.defaultdict(list)
for scale in ('standard','large'):
    for a in json.loads((d/scale/'val/sliced.bbox.json').read_bytes()):
        x,y,w,h=a['bbox']
        groups[a['image_id']].append([x,y,x+w,y+h,a['score'],a['category_id']])
assert set(groups)==ids
out=[]
for i,rows in groups.items():
    v=np.array(rows)
    b,s,l=v[:,:4],v[:,4],v[:,5].astype(int)
    for j in batched_nms(torch.from_numpy(b),torch.from_numpy(s),torch.from_numpy(l),.6).numpy()[:100]:
        x,y,u,w=b[j]
        out.append(dict(image_id=i,category_id=int(l[j]),score=float(s[j]),bbox=[float(x),float(y),float(u-x),float(w-y)]))
r=evaluate(str(g),out,100)
print(r)
(root/'docs/v3/hr_multiscale.json').write_text(json.dumps(dict(images=len(ids),detections=len(out),metrics=r),indent=2))
