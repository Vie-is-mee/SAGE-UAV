"""VAL-only late fusion, no fitting. Compare the same cached candidates."""
import collections,json,sys,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from src.eval_maxdets import evaluate
base=Path('I:/cs331_kaggle_out')
gt=base/'k01/data/annotations/instances_val.json'
ids={i['id'] for i in json.loads(gt.read_bytes())['images']}
base=base/'khiemvn'
hr=base/'cs331-v3-tv1-hr-dens-2026/v1/infer'
p2=base/'cs331-v3-tv1-p2rb-sf-2026/v2/infer/P2SF'
def reduce(v,method):
    b=v[:,:4]
    s=v[:,4].copy()
    labels=v[:,5]
    area=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    for _ in range(min(100,len(v))):
        i=s.argmax()
        if s[i]<=0:break
        x,y,u,w=b[i]
        yield dict(category_id=int(labels[i]),bbox=[x,y,u-x,w-y],score=float(s[i]))
        s[i]=0
        j=np.flatnonzero((labels==labels[i])&(s>0))
        a,c,d,e=b[j].T
        inter=np.maximum(0,np.minimum(u,d)-np.maximum(x,a))*np.maximum(0,np.minimum(w,e)-np.maximum(y,c))
        iou=inter/np.maximum(area[i]+area[j]-inter,1e-12)
        if method=='soft':
            s[j]*=np.exp(-iou**2/.5)
        else:
            if method=='diou':
                diag=(np.maximum(u,d)-np.minimum(x,a))**2+(np.maximum(w,e)-np.minimum(y,c))**2
                iou-=((a+d-x-u)**2+(c+e-y-w)**2)/(4*np.maximum(diag,1e-12))
            s[j[iou>.6]]=0
results={}
dcn=base/'cs331-v3-tv1-dcn-dens-2026/v1/infer/standard'
for key,paths in {'hr_p2':(hr/'large',p2),'hr_dcn':(hr/'large',dcn),'hr_both_p2':(hr/'large',hr/'standard',p2)}.items():
    method='soft'
    groups=collections.defaultdict(list)
    for path in paths:
        rows=json.loads((path/'val/sliced.bbox.json').read_bytes())
        assert {a['image_id'] for a in rows}==ids
        for a in rows:
            x,y,w,h=a['bbox']
            groups[a['image_id']].append((x,y,x+w,y+h,a['score'],a['category_id']))
    out=[dict(image_id=i,**r) for i,v in groups.items() for r in reduce(np.array(v),method)]
    metrics=evaluate(str(gt),out,100)
    print(key,len(out),metrics,flush=True)
    results[key]=dict(n=len(out),images=len(groups),metrics=metrics)
    (root/'docs/v3/hr_soft_pairs.json').write_text(json.dumps(results,indent=2))
