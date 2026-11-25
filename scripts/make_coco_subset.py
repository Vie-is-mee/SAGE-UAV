"""Deterministic COCO subset for quick GPU smoke test; never report as full benchmark."""
import argparse,json
from pathlib import Path

def subset(input_root,output_root,split,max_images):
    src=Path(input_root).resolve();dst=Path(output_root).resolve()
    source=src/'annotations'/f'instances_{split}.json'
    data=json.loads(source.read_text())
    images=sorted(data['images'],key=lambda x:x['file_name'])[:max_images]
    ids={x['id'] for x in images}
    ann=[a for a in data['annotations'] if a['image_id'] in ids]
    dst_images=dst/'images'/split
    dst_images.parent.mkdir(parents=True,exist_ok=True)
    if not dst_images.exists():dst_images.symlink_to((src/'images'/split).resolve(),target_is_directory=True)
    (dst/'annotations').mkdir(parents=True,exist_ok=True)
    payload=dict(data);payload['images']=images;payload['annotations']=ann
    output=dst/'annotations'/f'instances_{split}.json'
    output.write_text(json.dumps(payload,ensure_ascii=False),encoding='utf-8')
    return {'split':split,'images':len(images),'boxes':len(ann),'output':str(output)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input-root',required=True);p.add_argument('--output-root',required=True)
    p.add_argument('--split',choices=['train','val'],required=True);p.add_argument('--max-images',type=int,default=64)
    a=p.parse_args();print(json.dumps(subset(a.input_root,a.output_root,a.split,a.max_images),indent=2))
