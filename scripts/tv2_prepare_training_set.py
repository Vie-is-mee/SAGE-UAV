"""Prepare a B1-approved synthetic COCO set for Kaggle GFL, without copying GBs.

Requires pseudo_coco.json emitted only by explicit --allow-pseudo.
Links source mosaic image directory read-only, validates every image and
the audited manifest, and never includes REVIEW images.
"""
import argparse
import json
import os
from pathlib import Path


def prepare_training_set(b1_dir, source_images, out_dir):
    b1_dir=Path(b1_dir)
    source_images=Path(source_images).resolve(strict=True)
    out_dir=Path(out_dir)
    pseudo_file=b1_dir/'pseudo_coco.json'
    if not pseudo_file.is_file():
        raise FileNotFoundError('Run B1 with --allow-pseudo first, after reviewing label policy')
    coco=json.loads(pseudo_file.read_text(encoding='utf-8'))
    manifest=json.loads((b1_dir/'manifest.json').read_text(encoding='utf-8'))
    ids={str(im['id']) for im in coco['images']}
    approved={str(item['image_id']) for item in manifest['synthetic']}
    if not ids or ids!=approved:
        raise ValueError('approved manifest must equal nonempty pseudo COCO image set')
    for im in coco['images']:
        name=im['file_name']
        if not isinstance(name,str) or Path(name).name!=name:
            raise ValueError('image filename may not escape mosaic folder')
        if not (source_images/name).is_file():
            raise FileNotFoundError(f'synthetic image missing: {name}')
    for a in coco['annotations']:
        if str(a['image_id']) not in ids:
            raise ValueError('annotation references an excluded image')
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('destination is nonempty; prevent accidental overwrite')
    out_dir.mkdir(parents=True,exist_ok=True)
    (out_dir/'instances.json').write_text(json.dumps(coco,ensure_ascii=False),encoding='utf-8')
    (out_dir/'tv2_quality_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    # Expected Kaggle/Linux environment supports symlinks. No invisible file copies.
    (out_dir/'images').symlink_to(source_images,target_is_directory=True)
    return {'images':len(coco['images']),'annotations':len(coco['annotations']),
            'path':str(out_dir),'quality_rows':len(manifest['synthetic']),
            'warning':'Pseudo-label proposals unverified unless independent human review has been completed.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--b1-dir',required=True)
    p.add_argument('--source-images',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    print(json.dumps(prepare_training_set(a.b1_dir,a.source_images,a.out),indent=2))


if __name__=='__main__':
    main()
