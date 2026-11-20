"""Reproducible CPU-only pilot for region selection on simulated object layouts."""
import sys, json, csv, argparse
from pathlib import Path
from random import Random
from statistics import mean,stdev
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.region_sampler import Box,select_regions,coverage_metrics

W,H=1024,768

def make_scene(seed:int):
    rng=Random(seed); boxes=[]
    # Synthetic dense vehicle clusters plus scattered very small and rare objects.
    centers=[(180,200),(680,180),(520,545)]
    for ci,(cx,cy) in enumerate(centers):
        for _ in range(30):
            w=rng.randint(12,25); h=rng.randint(8,17)
            x=min(W-w-2,max(2,rng.gauss(cx,95)))
            y=min(H-h-2,max(2,rng.gauss(cy,75)))
            boxes.append(Box(x,y,w,h,4 if ci%2==0 else 1))
    # Rare small targets and distant background targets.
    for _ in range(32):
        sz=rng.randint(5,11)
        boxes.append(Box(rng.randint(4,W-sz-4),rng.randint(4,H-sz-4),sz,sz,rng.choice((2,3,10))))
    for _ in range(12):
        bw=rng.randint(20,45); bh=rng.randint(12,30)
        boxes.append(Box(rng.randint(4,W-bw-4),rng.randint(4,H-bh-4),bw,bh,rng.choice((5,6,9))))
    return boxes

def draw_scene(boxes,regions,dst,caption):
    img=Image.new('RGB',(W,H),(243,244,241));d=ImageDraw.Draw(img)
    for x in range(0,W,160):d.rectangle((x,0,x+46,H),fill=(220,223,223))
    for y in range(0,H,170):d.rectangle((0,y,W,y+45),fill=(224,226,226))
    colors={4:(22,80,135),1:(22,80,135),2:(185,65,32),3:(185,65,32),10:(185,65,32)}
    for b in boxes:d.rectangle((b.x,b.y,b.x+b.w,b.y+b.h),outline=colors.get(b.category,(75,94,62)),width=2)
    for i,r in enumerate(regions):
        d.rectangle((r.x,r.y,r.x+r.size,r.y+r.size),outline=(23,136,77),width=4)
        d.text((r.x+4,r.y+3),f'{i+1}',fill=(0,105,42))
    d.rectangle((0,H-27,W,H),fill=(255,255,255))
    d.text((10,H-20),caption,fill=(30,30,30))
    img.save(dst)

def main():
    a=argparse.ArgumentParser();a.add_argument('--n-scenes',type=int,default=30)
    a.add_argument('--budget',type=int,default=4);a.add_argument('--seed',type=int,default=2026)
    a.add_argument('--out',default='results/cpu_pilot')
    args=a.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i in range(args.n_scenes):
        boxes=make_scene(args.seed+i)
        for method in ('random','density','adaptive'):
            regions=select_regions(boxes,W,H,args.budget,256,method,args.seed+i)
            metrics=coverage_metrics(boxes,regions)
            rows.append(dict(scene=i,method=method,**metrics))
            if i==0:
                draw_scene(boxes,regions,out/f'preview_{method}.png',f'{method} | covered {metrics["covered"]}/{metrics["total"]} | tiny {metrics["tiny_covered"]}/{metrics["tiny_total"]}')
    with (out/'per_scene.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    metrics=['coverage','tiny_coverage','class_coverage']
    summary={}
    for method in ('random','density','adaptive'):
        z=[q for q in rows if q['method']==method]
        summary[method]={metric:{'mean':round(mean(v[metric] for v in z),4),
                                  'sd':round(stdev(v[metric] for v in z),4) if len(z)>1 else 0.}
                        for metric in metrics}
    report={'experiment':'CPU synthetic layout pilot. NOT detector training and NOT VisDrone.',
            'data':'Artificial layouts of dense cars and scattered tiny targets',
            'seed':args.seed,'scenes':args.n_scenes,'patch_budget':args.budget,'patch_size':256,
            'methods':{'random':'Uniform candidate region sampling',
                       'density':'Greedy novel-object count (same patch budget)',
                       'adaptive':'Proposed size/rarity weighted novel-object coverage'},
            'summary':summary,
            'limitations':['Synthetic target coordinates and classes, not actual camera imagery',
                            'Only geometric coverage measured; AP/mAP not measured',
                            'Adaptive method is not official UAVGen code',
                            'Results cannot demonstrate accuracy improvements on VisDrone']}
    (out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
