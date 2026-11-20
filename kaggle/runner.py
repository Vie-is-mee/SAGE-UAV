"""Kaggle job runner for SAGE-UAV (runs under Kaggle's system Python).

Stages (comma separated via --stages):
  prep   : locate VisDrone, convert train/val/test-dev to COCO (crowd = ignore/others),
           split TRAIN into FIT/MONITOR by video sequence, D0 statistics.
  env    : isolated Python 3.10 venv (uv) with torch 2.1.2+cu121, mmcv 2.1.0, mmdet 3.3.0.
  train  : write GFL config and train (DDP when >1 GPU), then evaluate on VAL.
Everything is logged to /kaggle/working/run_log.json; a failing stage is recorded and
later stages that depend on it are skipped. No result is fabricated: metrics are only
copied from MMDetection's own evaluator output.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get('SAGE_WORK', '/kaggle/working'))
INPUT = os.environ.get('SAGE_INPUT', '/kaggle/input')
DATA = WORK / 'data'
VENV = Path('/tmp/mmvenv')
VPY = VENV / 'bin' / 'python'
LOG = {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'stages': {}}
sys.path.insert(0, str(CODE))


def save_log():
    (WORK / 'run_log.json').write_text(json.dumps(LOG, indent=2, ensure_ascii=False), encoding='utf-8')


def sh(cmd, log_name, env=None, timeout=None):
    """Run a command, tee output to WORK/logs/<log_name>.log, raise on failure."""
    (WORK / 'logs').mkdir(parents=True, exist_ok=True)
    path = WORK / 'logs' / f'{log_name}.log'
    t0 = time.time()
    with open(path, 'a', encoding='utf-8') as f:
        f.write(f'$ {cmd}\n')
        f.flush()
        p = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    dt = round(time.time() - t0, 1)
    if p.returncode != 0:
        tail = path.read_text(encoding='utf-8', errors='replace')[-3000:]
        raise RuntimeError(f'command failed rc={p.returncode} after {dt}s: {cmd}\n--- tail ---\n{tail}')
    return dt


# ---------------------------------------------------------------- prep
def find_split_dirs():
    found = {}
    for root, dirs, _ in os.walk(INPUT):
        for d in dirs:
            low = d.lower()
            for split, key in (('train', 'det-train'), ('val', 'det-val'), ('test-dev', 'det-test-dev')):
                if key in low and split not in found:
                    p = Path(root) / d
                    if (p / 'images').is_dir() and (p / 'annotations').is_dir():
                        found[split] = p
    return found


def stage_prep(args):
    from src.visdrone import convert_split
    found = find_split_dirs()
    LOG['stages']['prep'] = {'found': {k: str(v) for k, v in found.items()}}
    save_log()
    if 'train' not in found or 'val' not in found:
        tree = subprocess.run(f'find {INPUT} -maxdepth 4 -type d | head -60', shell=True,
                              capture_output=True, text=True).stdout
        raise FileNotFoundError('VisDrone train/val with annotations not found. Tree:\n' + tree)
    summary = {}
    for split, src in found.items():
        summary[split] = convert_split(str(src), str(DATA), split.replace('-', ''))
    LOG['stages']['prep']['convert'] = summary
    save_log()
    ann = DATA / 'annotations'
    sh(f'"{sys.executable}" "{CODE}/scripts/split_train_fit_monitor.py" --coco-train "{ann}/instances_train.json" '
       f'--out "{ann}" --monitor-fraction 0.15 --group-regex "^(\\d{{7}})_" --seed 2026', 'prep_split')
    LOG['stages']['prep']['split'] = json.loads((ann / 'manifest.json').read_text())
    pairs = ' '.join(f'"{s}={ann}/instances_{s}.json"' for s in
                     ['train', 'train_fit', 'train_monitor', 'val'] + (['testdev'] if 'test-dev' in found else []))
    sh(f'"{sys.executable}" "{CODE}/scripts/d0_stats.py" --coco {pairs} --out "{WORK}/d0"', 'prep_d0')
    (DATA / 'image_dirs.json').write_text(json.dumps({k.replace('-', ''): str(v / 'images')
                                                      for k, v in found.items()}, indent=2))


def image_dirs():
    p = DATA / 'image_dirs.json'
    if p.exists():
        return json.loads(p.read_text())
    return {k.replace('-', ''): str(v / 'images') for k, v in find_split_dirs().items()}


# ---------------------------------------------------------------- env
def stage_env(args):
    t = {}
    t['uv'] = sh(f'{sys.executable} -m pip install -q uv', 'env')
    uv = f'{sys.executable} -m uv'
    envv = dict(os.environ, UV_CACHE_DIR='/tmp/uvcache', UV_PYTHON_INSTALL_DIR='/tmp/uvpy')
    t['venv'] = sh(f'{uv} venv {VENV} --python 3.10 --python-preference only-managed', 'env', env=envv)
    pin = f'{uv} pip install --python {VPY}'
    t['torch'] = sh(f'{pin} torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121',
                    'env', env=envv)
    t['mmcv'] = sh(f'{pin} mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html',
                   'env', env=envv)
    t['mmdet'] = sh(f'{pin} "mmengine==0.10.4" "mmdet==3.3.0" "numpy<2" "opencv-python-headless<4.11" '
                    f'pycocotools "setuptools<70" ftfy regex', 'env', env=envv)
    probe = ("import torch,mmcv,mmdet,mmengine,json;from mmcv.ops import nms;"
             "print(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,"
             "gpus=torch.cuda.device_count(),names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],"
             "mmcv=mmcv.__version__,mmdet=mmdet.__version__,mmengine=mmengine.__version__)))")
    out = subprocess.run([str(VPY), '-c', probe], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError('probe failed: ' + out.stderr[-2000:])
    LOG['stages']['env'] = {'seconds': t, 'versions': json.loads(out.stdout.strip().splitlines()[-1])}


# ---------------------------------------------------------------- train
def subset_coco(src: Path, dst: Path, n: int, seed: int = 2026):
    d = json.loads(src.read_text())
    ims = sorted(d['images'], key=lambda x: x['id'])
    ims = random.Random(seed).sample(ims, min(n, len(ims)))
    ids = {i['id'] for i in ims}
    d['images'] = ims
    d['annotations'] = [a for a in d['annotations'] if a['image_id'] in ids]
    dst.write_text(json.dumps(d))
    return dst


def stage_train(args):
    ann = DATA / 'annotations'
    if not ann.exists():
        # annotations produced by an earlier kernel attached as kernel source
        cands = [Path(r) for r, _, fs in os.walk(INPUT) if 'instances_train_fit.json' in fs]
        if not cands:
            raise FileNotFoundError('no COCO annotations: run prep or attach the prep kernel output')
        ann = cands[0]
    imgs = image_dirs()
    train_ann = ann / f'instances_{args.train_split}.json'
    val_ann = ann / 'instances_val.json'
    run_dir = WORK / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.subset_train:
        train_ann = subset_coco(train_ann, run_dir / 'train_subset.json', args.subset_train)
    if args.subset_val:
        val_ann = subset_coco(val_ann, run_dir / 'val_subset.json', args.subset_val)
    train_img = imgs['train']
    cfg = run_dir / 'config.py'
    sh(f'{VPY} {CODE}/kaggle/make_config.py --out {cfg} --train-ann {train_ann} --train-img {train_img} '
       f'--val-ann {val_ann} --val-img {imgs["val"]} --epochs {args.epochs} --max-iters {args.max_iters} '
       f'--batch {args.batch} --workers {args.workers} --lr-per-img {args.lr_per_img} --seed {args.seed} '
       f'--gpus {args.gpus} --load-from "{args.load_from}" --val-interval {args.val_interval}', 'config')
    tools = subprocess.run([str(VPY), '-c', 'import mmdet,os;print(os.path.join(os.path.dirname(mmdet.__file__),".mim","tools"))'],
                           capture_output=True, text=True).stdout.strip()
    amp = '--amp' if args.gpus > 0 else ''
    env = dict(os.environ, PYTHONPATH=str(CODE), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    wd = run_dir / 'work'
    t0 = time.time()
    if args.gpus > 1:
        cmd = (f'{VPY} -m torch.distributed.run --nproc_per_node={args.gpus} --master_port=29511 '
               f'{tools}/train.py {cfg} --work-dir {wd} --launcher pytorch {amp}')
    else:
        cmd = f'{VPY} {tools}/train.py {cfg} --work-dir {wd} {amp}'
    LOG['stages'][f'train:{args.run_name}'] = {'cmd': cmd, 'status': 'running'}
    save_log()
    sh(cmd, f'train_{args.run_name}', env=env, timeout=args.timeout_hours * 3600)
    train_s = round(time.time() - t0, 1)
    # collect metrics written by mmengine (scalars.json lines with coco/* keys)
    metrics = []
    for f in wd.rglob('scalars.json'):
        for line in f.read_text().splitlines():
            row = json.loads(line)
            if any(k.startswith('coco/') for k in row):
                metrics.append(row)
    iters = [json.loads(l) for f in wd.rglob('scalars.json') for l in f.read_text().splitlines()]
    times = [r['time'] for r in iters if 'time' in r and 'loss' in r]
    mem = [r['memory'] for r in iters if 'memory' in r]
    res = {'train_seconds_including_eval': train_s, 'val_metrics': metrics,
           'median_iter_time_s': (sorted(times)[len(times) // 2] if times else None),
           'max_memory_mb': max(mem) if mem else None,
           'train_ann': str(train_ann), 'val_ann': str(val_ann)}
    (run_dir / 'metrics.json').write_text(json.dumps(res, indent=2))
    LOG['stages'][f'train:{args.run_name}'].update(**{k: v for k, v in res.items() if k != 'val_metrics'},
                                                   last_val=metrics[-1] if metrics else None)
    # keep only the final checkpoint in outputs (size)
    ckpts = sorted(wd.glob('epoch_*.pth')) + sorted(wd.glob('iter_*.pth'))
    for c in ckpts[:-1]:
        c.unlink()


STAGES = {'prep': stage_prep, 'env': stage_env, 'train': stage_train}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='prep')
    ap.add_argument('--run-name', default='smoke')
    ap.add_argument('--train-split', default='train_fit')
    ap.add_argument('--subset-train', type=int, default=0)
    ap.add_argument('--subset-val', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--max-iters', type=int, default=0, help='>0: iteration-based loop instead of epochs')
    ap.add_argument('--val-interval', type=int, default=0, help='0 = only at the end')
    ap.add_argument('--batch', type=int, default=4, help='images per GPU')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--lr-per-img', type=float, default=0.01 / 16)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--gpus', type=int, default=-1, help='-1 = autodetect')
    ap.add_argument('--load-from', default='')
    ap.add_argument('--timeout-hours', type=float, default=11.0)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    LOG['args'] = vars(args)
    failed = set()
    for st in args.stages.split(','):
        if st == 'train' and failed & {'env', 'prep'}:
            LOG['stages'][f'train:{args.run_name}'] = {'status': 'skipped (earlier failure)'}
            continue
        key = f'train:{args.run_name}' if st == 'train' else st
        t0 = time.time()
        try:
            if st == 'train' and args.gpus < 0:
                out = subprocess.run([str(VPY), '-c', 'import torch;print(torch.cuda.device_count())'],
                                     capture_output=True, text=True)
                args.gpus = int(out.stdout.strip() or 0)
            STAGES[st](args)
            LOG['stages'].setdefault(key, {})
            LOG['stages'][key]['seconds_total'] = round(time.time() - t0, 1)
            LOG['stages'][key]['status'] = 'done'
        except Exception as e:  # record, keep going so logs/outputs are saved
            failed.add(st)
            LOG['stages'].setdefault(key, {}).update(status='FAILED', error=str(e)[-4000:],
                                                     trace=traceback.format_exc()[-3000:])
        save_log()
    LOG['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save_log()
    print(json.dumps(LOG, indent=2, ensure_ascii=False)[-6000:])


if __name__ == '__main__':
    main()
