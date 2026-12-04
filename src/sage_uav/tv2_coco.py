"""TV2 B1: audit TV1 mosaic COCO with original+flipped detector outputs.

Strict provenance: all mosaic source file names must belong to TRAIN-FIT.
By default only evidence/quality proxy is exported; unverified automatic
annotations require an explicit opt-in. REVIEW excludes the entire image.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from .labels import compare_reference, refine_labels, unflip_predictions
from .mixing import quality_score


def xyxy(b):
    if len(b) != 4 or any(not math.isfinite(float(x)) for x in b):
        raise ValueError('invalid COCO box')
    x,y,w,h = map(float,b)
    if min(x,y) < 0 or min(w,h) <= 0:
        raise ValueError('invalid COCO geometry')
    return [x,y,x+w,y+h]


def xywh(b):
    return [b[0],b[1],b[2]-b[0],b[3]-b[1]]


def as_predictions(rows,ids):
    grouped=defaultdict(list)
    for p in rows:
        if p.get('image_id') not in ids:
            raise ValueError('prediction references image outside synthetic COCO')
        cat=p.get('category_id')
        if type(cat) is not int or not 1 <= cat <= 10:
            continue
        grouped[p['image_id']].append(dict(class_id=cat,box=xyxy(p['bbox']),confidence=p['score']))
    return grouped


def prepare_b1(fit_coco,synth_coco,provenance,raw,raw_flip,
               reference=None,min_conf=.7,mode='full',allow_pseudo=False):
    images=synth_coco['images']
    if not isinstance(provenance,list) or len(provenance)!=len(images):
        raise ValueError('TV1 synthetic_manifest must align with COCO images')
    fit_names={im['file_name']:im['id'] for im in fit_coco['images']}
    if len(fit_names)!=len(fit_coco['images']):
        raise ValueError('duplicate TRAIN-FIT image names')
    ids={im['id'] for im in images}
    if len(ids)!=len(images):
        raise ValueError('duplicate synthetic image IDs')
    originals=as_predictions(raw,ids)
    flips=as_predictions(raw_flip,ids)
    grouped=defaultdict(list)
    for a in synth_coco['annotations']:
        if a['image_id'] not in ids:
            raise ValueError('annotation outside synthetic images')
        if not a.get('iscrowd'):
            grouped[a['image_id']].append(a)
    human=defaultdict(list)
    if reference is not None:
        if {im['id'] for im in reference['images']}!=ids:
            raise ValueError('human reference must use the same image IDs')
        for a in reference['annotations']:
            if a['image_id'] not in ids:
                raise ValueError('human annotation outside synthetic images')
            if not a.get('iscrowd'):
                human[a['image_id']].append(dict(class_id=a['category_id'],box=xyxy(a['bbox'])))
    frequencies=Counter(a['category_id'] for a in fit_coco['annotations']
                        if not a.get('iscrowd') and 1<=a['category_id']<=10)
    values=sorted(frequencies.values())
    med=values[len(values)//2] if values else 0
    decisions,quality,rejected,kept,stats,modified=[],[],[],[],[],[]
    for im,prov in zip(images,provenance):
        iid=im['id']
        if Path(prov.get('image_path','')).name!=im['file_name']:
            raise ValueError('manifest/image name mismatch')
        sources=prov.get('sources')
        if not isinstance(sources,list) or not sources:
            raise ValueError('mosaic has no original source provenance')
        src_ids=[]
        for origin in sources:
            name=origin.get('file_name')
            if name not in fit_names:
                raise ValueError('source outside TRAIN-FIT detected')
            src_ids.append(fit_names[name])
        originals_anns=grouped[iid]
        layout=[dict(class_id=a['category_id'],box=xyxy(a['bbox'])) for a in originals_anns]
        original_preds=[p for p in originals[iid] if p['confidence']>=min_conf]
        flipped_preds=[p for p in flips[iid] if p['confidence']>=min_conf]
        unflipped=unflip_predictions(flipped_preds,im['width'])
        result=refine_labels(layout,original_preds,unflipped,mode=mode,min_conf=min_conf,image_id=iid)
        for d in result['decisions']:
            j=d['index']
            decisions.append(dict(source_annotation_id=originals_anns[j]['id'] if j is not None else '',**d))
        if reference is not None:
            stats.append(dict(image_id=iid,**compare_reference(layout,result,human[iid])))
        n_review=result['counts']['REVIEW']
        n_accept=result['counts']['KEEP']+result['counts']['ADJUST']
        eligible=n_review==0 and n_accept>0
        if eligible:
            kept.append(im)
            for d in result['decisions']:
                a=dict(originals_anns[d['index']])
                if d['action']=='ADJUST':
                    b=xywh(d['new_box'])
                    a.update(bbox=b,area=b[2]*b[3],label_refinement='unverified_teacher')
                modified.append(a)
            # Preserve ignored/border-cut regions in the synthetic training COCO.
            modified.extend(dict(a) for a in synth_coco['annotations']
                            if a['image_id']==iid and a.get('iscrowd'))
        else:
            rejected.append(dict(image_id=iid,reason='review_required',review=n_review))
        overlaps=[d['consistency'] for d in result['decisions']
                  if d['index'] is not None and d['consistency'] is not None]
        q_label=n_accept/(n_accept+n_review) if n_accept+n_review else 0.
        q_consistency=sum(overlaps)/len(overlaps) if overlaps else 0.
        categories=[a['category_id'] for a in originals_anns]
        q_balance=(sum(min(1.,math.sqrt(med/frequencies[c])) for c in categories if frequencies.get(c))
                   /len(categories)) if categories else 0.
        q=dict(image_id=str(iid),origin='synthetic',source_split='train_fit',
               source_image_ids=sorted(set(src_ids)),generator_type=prov.get('generator_type','unknown'),
               label_quality=round(q_label,6),consistency=round(q_consistency,6),
               class_balance=round(q_balance,6),needs_review=not eligible,
               reference_provided=reference is not None)
        q['quality_proxy']=quality_score(q)
        quality.append(q)
    result=dict(
        audit=dict(images=len(images),accepted=len(kept),excluded=len(rejected),
                   decisions=len(decisions),human_reference=reference is not None,
                   warning='Teacher agreement is a PROXY, not human-verified label quality.'),
        decisions=decisions,metrics=stats,excluded=rejected,
        manifest=dict(real_image_ids=[str(im['id']) for im in fit_coco['images']],
                      synthetic=[dict(q) for q in quality if not q['needs_review']],
                      rejected=[dict(q) for q in quality if q['needs_review']]))
    if allow_pseudo:
        result['pseudo_coco']=dict(
            info={'description':'UNVERIFIED auto-refined pseudo-labels, TRAIN-FIT only'},
            images=kept,annotations=modified,categories=synth_coco['categories'])
    return result


def main():
    ap=argparse.ArgumentParser(description='B1 COCO audit and B2 quality manifest')
    for name in ('fit-coco','synthetic-coco','manifest','predictions','predictions-flip','out'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--human-coco',default='')
    ap.add_argument('--min-conf',type=float,default=.7)
    ap.add_argument('--mode',choices=('lr_proxy','scale_only','stability_only','full'),default='full')
    ap.add_argument('--allow-pseudo',action='store_true')
    ap.add_argument('--limit-images',type=int,default=0,help='First N images for a small audited subset; 0 = all')
    args=ap.parse_args()
    def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
    synthetic=load(args.synthetic_coco)
    provenance=load(args.manifest)
    original=load(args.predictions)
    flipped=load(args.predictions_flip)
    reference=load(args.human_coco) if args.human_coco else None
    if args.limit_images < 0:
        raise ValueError('limit-images cannot be negative')
    if args.limit_images:
        ids={im['id'] for im in synthetic['images'][:args.limit_images]}
        synthetic=dict(synthetic,images=synthetic['images'][:args.limit_images],
                       annotations=[a for a in synthetic['annotations'] if a['image_id'] in ids])
        provenance=provenance[:args.limit_images]
        original=[p for p in original if p['image_id'] in ids]
        flipped=[p for p in flipped if p['image_id'] in ids]
        if reference is not None:
            reference=dict(reference,images=[i for i in reference['images'] if i['id'] in ids],
                           annotations=[a for a in reference['annotations'] if a['image_id'] in ids])
    out=prepare_b1(load(args.fit_coco),synthetic,provenance,original,flipped,
                   reference=reference,min_conf=args.min_conf,mode=args.mode,
                   allow_pseudo=args.allow_pseudo)
    dest=Path(args.out)
    dest.mkdir(parents=True,exist_ok=True)
    for field in ('audit','manifest','excluded','metrics'):
        (dest/(field+'.json')).write_text(json.dumps(out[field],indent=2,ensure_ascii=False),encoding='utf-8')
    fields=['image_id','source_annotation_id','class_id','old_box','new_box','action','reason',
            'confidence','match','center_error','consistency','stable']
    with (dest/'label_decisions.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for row in out['decisions']:
            writer.writerow({key:json.dumps(row.get(key)) if isinstance(row.get(key),(list,dict))
                             else row.get(key) for key in fields})
    if args.allow_pseudo:
        (dest/'pseudo_coco.json').write_text(json.dumps(out['pseudo_coco']),encoding='utf-8')
    print(json.dumps(out['audit'],indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
