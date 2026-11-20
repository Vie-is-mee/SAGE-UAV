"""SAGE-UAV proposed method ③: error-aware, class-diverse TRAIN-MONITOR mining.

Use predictions on held-out TRAIN-MONITOR generated from TRAIN. Never mine val/test.
Input COCO gt and COCO detection predictions, both XYWH absolute pixels.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import sqrt
from random import Random


def iou_xywh(a,b):
    ax,ay,aw,ah=map(float,a); bx,by,bw,bh=map(float,b)
    if min(aw,ah,bw,bh)<=0: return 0.
    w=max(0,min(ax+aw,bx+bw)-max(ax,bx));h=max(0,min(ay+ah,by+bh)-max(ay,by))
    x=w*h;return x/max(1e-9,aw*ah+bw*bh-x)


def classify_errors(gt_anns:list[dict], predictions:list[dict], *, threshold=.5,
                    min_conf=.05, tiny_px=12.)->dict:
    """Greedy 1:1 same-class TP matching; explicit error bins for remaining GT."""
    gt=[g for g in gt_anns if not g.get('iscrowd') and int(g['category_id'])>0]
    pr=[p for p in predictions if float(p.get('score',1))>=min_conf]
    pr=sorted(pr,key=lambda a:-float(a.get('score',1)))
    matched_gt=set();matched_pred=set();details=[]
    for p_idx,p in enumerate(pr):
        pairs=[(iou_xywh(p['bbox'],g['bbox']),g_idx) for g_idx,g in enumerate(gt)
               if g_idx not in matched_gt and int(g['category_id'])==int(p['category_id'])]
        if not pairs:continue
        overlap,j=max(pairs)
        if overlap>=threshold:
            matched_gt.add(j);matched_pred.add(p_idx)
    errors=Counter();affected_classes=Counter();weighted=0.
    for idx,g in enumerate(gt):
        if idx in matched_gt:continue
        max_same=max((iou_xywh(g['bbox'],p['bbox']) for p in pr
                      if p['category_id']==g['category_id']),default=0.)
        max_other=max((iou_xywh(g['bbox'],p['bbox']) for p in pr
                       if p['category_id']!=g['category_id']),default=0.)
        kind=('wrong_class' if max_other>=threshold else
              'localization' if max_same>=.1 else 'missed')
        size=max(float(g['bbox'][2]),float(g['bbox'][3]))
        size_weight=3. if size<=tiny_px else (1.5 if size<=32 else 1.)
        severity={'missed':1.,'wrong_class':1.2,'localization':.75}[kind]
        weighted+=size_weight*severity
        errors[kind]+=1;affected_classes[int(g['category_id'])]+=1
        details.append({'category_id':int(g['category_id']),'error':kind,
                        'size_px':size,'weighted_error':round(size_weight*severity,4)})
    fp=sum(1 for i,p in enumerate(pr) if i not in matched_pred and
           max((iou_xywh(p['bbox'],g['bbox']) for g in gt),default=0.)<.1)
    errors['false_positive']=fp
    weighted+=.25*fp
    return {'score':round(weighted,5),'errors':dict(errors),
            'per_class':dict(affected_classes),'detail':details,
            'n_gt':len(gt),'n_pred':len(pr),'n_matched':len(matched_gt)}


def select_hard_examples(gt_coco:dict,predictions:list[dict],monitor_ids:list[int],*,
                         budget:int,method:str='balanced',seed:int=2026)->dict:
    """Strategies: random, hard_only, balanced (75% hard, 25% diversity/exploration)."""
    if method not in ('random','hard_only','balanced'):
        raise ValueError('invalid method')
    if budget<0:raise ValueError('budget must be >=0')
    available_ids={int(im['id']) for im in gt_coco['images']}
    ids=list(dict.fromkeys(map(int,monitor_ids)))
    if not ids or any(i not in available_ids for i in ids):
        raise ValueError('monitor_ids empty or not entirely in COCO image IDs')
    gt=defaultdict(list);pr=defaultdict(list)
    for a in gt_coco['annotations']:
        if int(a['image_id']) in ids:gt[int(a['image_id'])].append(a)
    for p in predictions:
        if int(p['image_id']) in ids:pr[int(p['image_id'])].append(p)
    audits={i:classify_errors(gt[i],pr[i]) for i in ids}
    budget=min(budget,len(ids));rng=Random(seed)
    if method=='random':picked=rng.sample(ids,budget)
    elif method=='hard_only':
        picked=sorted(ids,key=lambda i:(-audits[i]['score'],i))[:budget]
    else:
        n_hard=max(0,round(.75*budget)); picked=[];remaining=set(ids);covered_classes=Counter()
        for _ in range(n_hard):
            if not remaining:break
            def utility(i):
                rare=sum(1/(1+covered_classes[int(cl)]) for cl in audits[i]['per_class'])
                return audits[i]['score']+0.65*rare
            chosen=max(sorted(remaining),key=lambda i:(utility(i),-i))
            picked.append(chosen);remaining.remove(chosen)
            covered_classes.update(int(k) for k in audits[chosen]['per_class'])
        if remaining:picked.extend(rng.sample(sorted(remaining),min(budget-len(picked),len(remaining))))
    return {'method':method,'budget':budget,'selected_image_ids':picked,
            'selected_score_sum':round(sum(audits[i]['score'] for i in picked),4),
            'selected_error_classes':sorted({int(c) for i in picked for c in audits[i]['per_class']}),
            'audits':{str(i):audits[i] for i in ids},'source_split':'train-monitor'}
