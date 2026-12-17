"""Stage 0b (VAL-only, Modal A100 40GB): evaluate HR-DENS with Gaussian Soft-NMS inside detector test_cfg.nms.

Single forward pass per image/scale (548 images x 5 passes x 2 scales = 5,480 passes total), saving:
  - standard/full         (1 pass, inner Soft-NMS)
  - standard/sliced_nms   (5 passes, inner Soft-NMS + outer hard NMS 0.6 — isolates inner Soft-NMS)
  - standard/sliced_soft  (5 passes, inner Soft-NMS + outer Gaussian Soft-NMS sigma=0.5)
  - large/full            (1 pass, inner Soft-NMS)
  - large/sliced_nms      (5 passes, inner Soft-NMS + outer hard NMS 0.6)
  - large/sliced_soft     (5 passes, inner Soft-NMS + outer Gaussian Soft-NMS sigma=0.5)

Requires explicit user confirmation and MODAL_PROFILE=anvi23052006 + RUN_STAGE0B=yes.
"""
import gzip
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
base = Path('I:/cs331_kaggle_out')
tmp = root / 'kaggle/build/hr_inner'
tmp.mkdir(parents=True, exist_ok=True)
val_zip = root / 'kaggle/build/hr_flip/val.zip'
ann = base / 'k01/data/annotations/instances_val.json'
ck = base / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/runs/DENS/work/iter_4854.pth'

expected_sha = json.loads((root / 'docs/v3/hr_dens.json').read_bytes())['weights']
actual_sha = hashlib.sha256(ck.read_bytes()).hexdigest()
assert actual_sha == expected_sha, f'checkpoint sha mismatch: {actual_sha} != {expected_sha}'

names = {i['file_name'] for i in json.loads(ann.read_bytes())['images']}
assert len(names) == 548 and all(Path(n).name == n for n in names)
if not val_zip.exists():
    val_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(base / 'e114_local/visdrone-dataset.zip') as z, zipfile.ZipFile(val_zip, 'w') as o:
        for n in z.namelist():
            if 'DET-val/images/' in n and Path(n).name in names:
                o.writestr(Path(n).name, z.read(n))
with zipfile.ZipFile(val_zip) as z:
    assert set(z.namelist()) == names and len(z.namelist()) == 548 and z.testzip() is None

WORKER_CODE = r'''
import json, math, os, time
from pathlib import Path
import mmcv
import numpy as np
import torch
from mmcv.ops import batched_nms
from mmdet.apis import inference_detector, init_detector
from mmengine.config import Config


def slice_windows(w, h, grid=2, overlap=0.2):
    def axis(n):
        size = math.ceil(n / (grid - (grid - 1) * overlap))
        if grid == 1 or size >= n:
            return [(0, n)]
        starts = [round(i * (n - size) / (grid - 1)) for i in range(grid)]
        return [(s, s + size) for s in starts]
    return [(x0, y0, x1, y1) for (y0, y1) in axis(h) for (x0, x1) in axis(w)]


def keep_mask_internal_edge(boxes, win, w, h, margin=2.0):
    x0, y0, x1, y1 = win
    bx0, by0, bx1, by1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    bad = boxes.new_zeros(len(boxes), dtype=bool)
    if x0 > 0:
        bad |= bx0 <= margin
    if y0 > 0:
        bad |= by0 <= margin
    if x1 < w:
        bad |= bx1 >= (x1 - x0) - margin
    if y1 < h:
        bad |= by1 >= (y1 - y0) - margin
    return ~bad


def to_coco(img_id, boxes, scores, labels, label2cat, keep=500):
    if len(boxes) == 0:
        return []
    order = scores.argsort(descending=True)[:keep]
    out = []
    for b, s, l in zip(boxes[order].tolist(), scores[order].tolist(), labels[order].tolist()):
        out.append({
            'image_id': img_id,
            'category_id': label2cat[l],
            'bbox': [round(b[0], 2), round(b[1], 2), round(b[2] - b[0], 2), round(b[3] - b[1], 2)],
            'score': round(s, 5),
        })
    return out


def run_scale(scale_name, cfg_path, ckpt_path, ann_path, img_dir, out_dir):
    cfg = Config.fromfile(cfg_path)
    cfg.model.test_cfg.max_per_img = 1000
    cfg.model.test_cfg.nms = dict(type='soft_nms', method='gaussian', sigma=0.5, iou_threshold=0.6, min_score=0.001)
    resize, = [x for x in cfg.test_dataloader.dataset.pipeline if x.type == 'Resize']
    assert tuple(resize.scale) == (1333, 800)
    if scale_name == 'large':
        resize.scale = (2000, 1200)
    print(f'=== SCALE {scale_name}: resize={resize.scale} inner_nms={cfg.model.test_cfg.nms} ===', flush=True)

    model = init_detector(cfg, ckpt_path, device='cuda:0')
    classes = model.dataset_meta['classes']
    coco = json.loads(Path(ann_path).read_text())
    name2cat = {c['name']: c['id'] for c in coco['categories']}
    label2cat = [name2cat[n] for n in classes]
    images = sorted(coco['images'], key=lambda x: x['id'])

    res_full, res_snms, res_ssoft = [], [], []
    t0, passes = time.time(), 0
    torch.cuda.reset_peak_memory_stats()

    soft_cfg = dict(type='soft_nms', method='gaussian', sigma=0.5, iou_threshold=0.6, min_score=0.001)
    hard_cfg = dict(type='nms', iou_threshold=0.6)

    for k, im in enumerate(images):
        img = mmcv.imread(str(Path(img_dir) / im['file_name']))
        h, w = img.shape[:2]
        crops, wins = [img], [None]
        for win in slice_windows(w, h, grid=2, overlap=0.2):
            crops.append(np.ascontiguousarray(img[win[1]:win[3], win[0]:win[2]]))
            wins.append(win)
        outs = inference_detector(model, crops)
        passes += len(crops)

        # 1) full pass only (outs[0])
        p0 = outs[0].pred_instances
        res_full.extend(to_coco(im['id'], p0.bboxes.cpu(), p0.scores.cpu(), p0.labels.cpu(), label2cat, keep=500))

        # Gather all 5 passes with internal edge filter
        B, S, L = [], [], []
        for out, win in zip(outs, wins):
            p = out.pred_instances
            boxes, scores, labels = p.bboxes, p.scores, p.labels
            if win is not None and len(boxes):
                m = keep_mask_internal_edge(boxes, win, w, h, margin=2.0)
                boxes, scores, labels = boxes[m].clone(), scores[m], labels[m]
                boxes[:, [0, 2]] += win[0]
                boxes[:, [1, 3]] += win[1]
            B.append(boxes.cpu()); S.append(scores.cpu()); L.append(labels.cpu())

        boxes_all = torch.cat(B)
        scores_all = torch.cat(S)
        labels_all = torch.cat(L)

        if len(boxes_all):
            # 2) outer hard NMS 0.6
            _, keep_h = batched_nms(boxes_all, scores_all, labels_all, hard_cfg)
            res_snms.extend(to_coco(im['id'], boxes_all[keep_h], scores_all[keep_h], labels_all[keep_h], label2cat, keep=500))

            # 3) outer Gaussian Soft-NMS sigma=0.5 (MUST use dets[:, 4] decayed scores!)
            dets_s, keep_s = batched_nms(boxes_all, scores_all, labels_all, soft_cfg)
            res_ssoft.extend(to_coco(im['id'], dets_s[:, :4], dets_s[:, 4], labels_all[keep_s], label2cat, keep=500))

        if k % 100 == 0:
            print(f'[{scale_name}] {k}/{len(images)} {time.time() - t0:.1f}s', flush=True)

    sec = round(time.time() - t0, 1)
    meta = {
        'scale': scale_name,
        'resize': list(resize.scale),
        'images': len(images),
        'passes': passes,
        'seconds': sec,
        'inner_nms': cfg.model.test_cfg.nms,
        'gpu': torch.cuda.get_device_name(0),
        'gpu_max_allocated_mb': round(torch.cuda.max_memory_allocated() / 2**20, 1),
        'gpu_max_reserved_mb': round(torch.cuda.max_memory_reserved() / 2**20, 1),
        'counts': {'full': len(res_full), 'sliced_nms': len(res_snms), 'sliced_soft': len(res_ssoft)},
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for tag, rows in [('full', res_full), ('sliced_nms', res_snms), ('sliced_soft', res_ssoft)]:
        (Path(out_dir) / f'{tag}.bbox.json').write_text(json.dumps(rows))
    (Path(out_dir) / 'meta.json').write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == '__main__':
    import sys
    out_root = Path(sys.argv[1])
    metas = {}
    for sc in ('standard', 'large'):
        metas[sc] = run_scale(sc, '/tmp/hr.py', '/job/hr.pth', '/job/val.json', '/tmp/val', out_root / sc)
    print('DONE ALL SCALES:', json.dumps(metas), flush=True)
'''

compile(WORKER_CODE, 'worker_inner.py', 'exec')
worker_path = tmp / 'worker_inner.py'
worker_path.write_text(WORKER_CODE, encoding='utf-8')
print('Verified checkpoint, VAL zip (548 imgs), and worker_inner.py syntax OK', flush=True)

if __name__ == '__main__' and os.getenv('RUN_STAGE0B') == 'yes':
    import modal

    assert os.environ.get('MODAL_PROFILE') == 'anvi23052006'
    app = modal.App('cs331-tv1-hr-inner-softnms')
    image = (
        modal.Image.debian_slim(python_version='3.11')
        .apt_install('libgl1', 'libglib2.0-0')
        .run_commands(
            'pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121',
            'pip install "numpy<2" "setuptools<70" "opencv-python<4.11" mmcv==2.1.0 --only-binary mmcv -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html mmengine==0.10.4 mmdet==3.3.0 pycocotools ftfy regex',
            'python -c "from mmdet.apis import init_detector; from mmcv.ops import batched_nms"',
        )
    )
    for p, n in [
        (ck, 'hr.pth'),
        (val_zip, 'val.zip'),
        (worker_path, 'worker_inner.py'),
        (ann, 'val.json'),
        (root / 'src/eval_maxdets.py', 'eval_maxdets.py'),
    ]:
        image = image.add_local_file(p, '/job/' + n)

    @app.function(
        image=image,
        gpu='A100-40GB',
        timeout=1800,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        cpu=4,
        serialized=True,
    )
    def run_inner_stage0b():
        import gzip as _gzip
        import subprocess
        import sys
        import mmdet
        import torch

        os.chdir('/job')
        sys.path.insert(0, '/job')
        assert torch.cuda.device_count() == 1 and 'A100' in torch.cuda.get_device_name()
        with zipfile.ZipFile('val.zip') as z:
            z.extractall('/tmp/val')
        cfg_base = Path(mmdet.__file__).parent / '.mim/configs/gfl/gfl_r50_fpn_1x_coco.py'
        Path('/tmp/hr.py').write_text(f"_base_ = {str(cfg_base)!r}\nmodel = dict(bbox_head=dict(num_classes=10))\n")
        subprocess.run([sys.executable, 'worker_inner.py', '/tmp/out'], check=True)

        from eval_maxdets import evaluate

        payload = {}
        for sc in ('standard', 'large'):
            sc_dir = Path('/tmp/out') / sc
            meta = json.loads((sc_dir / 'meta.json').read_bytes())
            assert meta['images'] == 548 and meta['passes'] == 2740
            sc_data = {'meta': meta, 'variants': {}}
            for tag in ('full', 'sliced_nms', 'sliced_soft'):
                raw_bytes = (sc_dir / f'{tag}.bbox.json').read_bytes()
                dets = json.loads(raw_bytes)
                m100 = evaluate('val.json', dets, 100)
                m500 = evaluate('val.json', dets, 500)
                print(f'EVAL {sc}/{tag}: @100={m100} @500={m500}', flush=True)
                sc_data['variants'][tag] = {
                    'metrics': {'@100': m100, '@500': m500},
                    'gz': _gzip.compress(raw_bytes, compresslevel=1),
                }
            payload[sc] = sc_data
        return payload

    t_start = time.time()
    with modal.enable_output(), app.run():
        res = run_inner_stage0b.remote()

    out_local = Path('I:/cs331_kaggle_out/v3_stage0b_hr_inner')
    summary = {'checkpoint_sha256': actual_sha, 'wall_seconds': round(time.time() - t_start, 1), 'scales': {}}
    for sc, sc_data in res.items():
        summary['scales'][sc] = {'meta': sc_data['meta'], 'variants': {}}
        for tag, v in sc_data['variants'].items():
            d = out_local / sc / 'val'
            d.mkdir(parents=True, exist_ok=True)
            raw = gzip.decompress(v['gz'])
            (d / f'{tag}.bbox.json').write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()
            summary['scales'][sc]['variants'][tag] = {'metrics': v['metrics'], 'bbox_sha256': sha}
        (out_local / sc / 'val' / 'meta.json').write_text(json.dumps(sc_data['meta'], indent=2))

    summary_path = root / 'docs/v3/hr_stage0b_inner.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('SAVED SUMMARY:', summary_path, flush=True)
