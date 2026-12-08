"""Materialize conservative B1-v2 proposals: preserve every original image and label."""
import argparse
import csv
import json
import math
from pathlib import Path


def apply_adjustments(coco, decisions):
    from copy import deepcopy
    out=deepcopy(coco)
    anns={str(a['id']):a for a in out['annotations']}
    ims={str(i['id']):i for i in out['images']}
    if len(anns)!=len(out['annotations']) or len(ims)!=len(out['images']):
        raise ValueError('duplicate COCO IDs')
    changed=set()
    for row in decisions:
        if row['action']!='ADJUST':
            continue
        key=str(row['source_annotation_id'])
        if key not in anns or key in changed: raise ValueError('unknown or repeated annotation ID')
        a=anns[key]
        if a.get('iscrowd') or str(a['image_id'])!=str(row['image_id']) or str(a['category_id'])!=str(row['class_id']):
            raise ValueError('annotation provenance mismatch')
        x,y,w,h=map(float,a['bbox'])
        old=list(map(float,json.loads(row['old_box'])))
        if any(abs(u-v)>1e-4 for u,v in zip(old,[x,y,x+w,y+h])) or len(old)!=4:
            raise ValueError('source coordinates mismatch')
        x1,y1,x2,y2=map(float,json.loads(row['new_box']))
        im=ims[str(a['image_id'])]
        if not all(map(math.isfinite,(x1,y1,x2,y2))) or not (0<=x1<x2<=im['width'] and 0<=y1<y2<=im['height']):
            raise ValueError('invalid adjusted box')
        a['bbox']=[x1,y1,x2-x1,y2-y1]; a['area']=(x2-x1)*(y2-y1)
        changed.add(key)
    return out,len(changed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original-coco',required=True)
    p.add_argument('--decisions',required=True)
    p.add_argument('--images',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    coco=json.loads(Path(a.original_coco).read_text(encoding='utf-8'))
    with open(a.decisions,encoding='utf-8',newline='') as f: out,n=apply_adjustments(coco,csv.DictReader(f))
    images=Path(a.images).resolve(strict=True)
    for im in out['images']:
        name=im['file_name']
        if Path(name).name!=name or not (images/name).is_file(): raise ValueError(f'missing/unsafe image {name}')
    dest=Path(a.out)
    if dest.exists(): raise FileExistsError(str(dest))
    dest.mkdir(parents=True)
    (dest/'instances.json').write_text(json.dumps(out,ensure_ascii=False),encoding='utf-8')
    (dest/'images').symlink_to(images,target_is_directory=True)
    print(json.dumps({'adjusted':n,'images':len(out['images']),'annotations':len(out['annotations']),
                      'claim':'conservative proposals only, not ground truth or exact historical checkpoint'}))
if __name__=='__main__': main()
