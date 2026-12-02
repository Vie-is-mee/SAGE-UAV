"""Run the SAME trained GFL teacher on original and horizontally flipped mosaics.

Outputs two COCO prediction files. Boxes in the second file use the
FLIPPED IMAGE coordinates; tv2_coco.py maps them back before consistency
checking. Run this only with TRAIN-FIT generated synthetic images.
"""
import argparse
import json
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for key in ('config','checkpoint','synthetic-coco','images','out'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int,default=0,help='Only for smoke tests; 0 = all synthetic images')
    a=p.parse_args()
    import numpy as np
    import mmcv
    from mmdet.apis import init_detector,inference_detector
    from mmengine.config import Config
    coco=json.loads(Path(a.synthetic_coco).read_text(encoding='utf-8'))
    model=init_detector(Config.fromfile(a.config),a.checkpoint,device=a.device)
    classes=model.dataset_meta.get('classes')
    if not classes:
        raise ValueError('teacher must expose dataset_meta.classes')
    names={c['name']:c['id'] for c in coco['categories']}
    try:
        category_ids=[names[name] for name in classes]
    except KeyError as err:
        raise ValueError(f'teacher class missing from synthetic COCO: {err}')
    images=coco['images'][:a.limit or None]
    originals,flips=[],[]
    began=time.time()
    for i,image in enumerate(images):
        pixels=mmcv.imread(str(Path(a.images)/image['file_name']))
        if pixels is None:
            raise FileNotFoundError(image['file_name'])
        h,w=pixels.shape[:2]
        if (w,h)!=(image['width'],image['height']):
            raise ValueError('image dimensions differ from COCO: '+image['file_name'])
        for flipped,destination in ((False,originals),(True,flips)):
            data=np.ascontiguousarray(pixels[:,::-1,:]) if flipped else pixels
            instance=inference_detector(model,data).pred_instances
            for box,score,label in zip(instance.bboxes.tolist(),instance.scores.tolist(),instance.labels.tolist()):
                x1,y1,x2,y2=box
                destination.append(dict(image_id=image['id'],category_id=category_ids[int(label)],
                                        bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],
                                        score=float(score)))
        if (i+1)%25==0:
            print(f'tv2 teacher progress {i+1}/{len(images)}',flush=True)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'predictions_original.json').write_text(json.dumps(originals),encoding='utf-8')
    (out/'predictions_flip_raw.json').write_text(json.dumps(flips),encoding='utf-8')
    (out/'prediction_provenance.json').write_text(json.dumps(dict(
        config=a.config,checkpoint=a.checkpoint,split='TRAIN-FIT-derived synthetic',
        images=len(images),original_detections=len(originals),
        flipped_detections=len(flips),seconds=round(time.time()-began,2),
        important='Do not use this teacher on official val/test to select data.'
    ),indent=2),encoding='utf-8')
    print(f'Predictions saved in {out}')


if __name__=='__main__':
    main()
