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
       f'--out "{ann}" --monitor-fraction 0.15 --group-regex "^(\\d{{7}})_" --seed 2026 --max-group-size 60', 'prep_split')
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


def find_ann_dir():
    explicit = os.environ.get('SAGE_ANN_DIR')
    if explicit:
        ann = Path(explicit)
        if not (ann / 'instances_train_fit.json').is_file():
            raise FileNotFoundError(f'invalid explicit annotation directory: {ann}')
        return ann
    ann = DATA / 'annotations'
    if (ann / 'instances_train_fit.json').exists():
        return ann
    cands = sorted(Path(r) for r, _, fs in os.walk(INPUT) if 'instances_train_fit.json' in fs)
    if not cands:
        raise FileNotFoundError('no COCO annotations: run prep or attach the prep kernel output')
    if os.environ.get('SAGE_STRICT_INPUTS') == '1' and len(cands) != 1:
        raise ValueError(f'ambiguous COCO directory: {cands}; set SAGE_ANN_DIR')
    return cands[0]


SCRATCH = Path('/tmp/sage_scratch')  # in-job generated sets (not copied to the kernel output)


def find_input_file(pattern: str) -> Path:
    explicit = Path(pattern)
    if explicit.is_absolute():
        if explicit.is_file():
            return explicit
        raise FileNotFoundError(str(explicit))
    if os.environ.get('SAGE_STRICT_INPUTS') == '1':
        hits = sorted({p.resolve() for root in (Path(INPUT), SCRATCH, WORK)
                       if root.exists() for p in root.rglob(pattern) if p.is_file()})
        if len(hits) != 1:
            raise ValueError(f'expected one input for {pattern}, found {hits}; use explicit path')
        return hits[0]
    for root in (Path(INPUT), SCRATCH, WORK):
        hits = sorted(root.rglob(pattern)) if root.exists() else []
        if hits:
            return hits[0]
    raise FileNotFoundError(f'{pattern} not found under {INPUT}, {SCRATCH} or {WORK}')


def mm_tools():
    return subprocess.run([str(VPY), '-c', 'import mmdet,os;print(os.path.join(os.path.dirname(mmdet.__file__),".mim","tools"))'],
                          capture_output=True, text=True).stdout.strip()


def last_checkpoint(wd: Path):
    ckpts = sorted(wd.glob('epoch_*.pth'), key=lambda c: int(c.stem.split('_')[1])) + \
        sorted(wd.glob('iter_*.pth'), key=lambda c: int(c.stem.split('_')[1]))
    return ckpts[-1] if ckpts else None


def stage_train(args):
    ann = find_ann_dir()
    imgs = image_dirs()
    run_dir = WORK / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    train_anns, train_imgs = [], []
    for sp in args.train_split.split('+'):          # e.g. train_fit  or  train_fit+train_monitor
        f = ann / f'instances_{sp}.json'
        if args.subset_train:
            f = subset_coco(f, run_dir / f'{sp}_subset.json', args.subset_train)
        train_anns.append(str(f))
        train_imgs.append(imgs['train'])
    for name in filter(None, args.synthetic.split(',')):  # synthetic sets from a gen kernel
        local_syn = WORK / 'syn' / name / 'instances.json'
        f = local_syn if local_syn.is_file() else find_input_file(f'syn/{name}/instances.json')
        train_anns.append(str(f))
        train_imgs.append(str(f.parent / 'images'))
    tv2_schedule_path = ''
    if args.tv2_schedule:
        if args.max_iters <= 0 or args.train_split not in ('train_fit', 'train') or len(train_anns) != 2:
            raise ValueError('B2 schedule requires --train-split train_fit|train, exactly one synthetic set, --max-iters > 0')
        cand = Path(args.tv2_schedule)
        schedule_path = cand if cand.is_file() else find_input_file(args.tv2_schedule)
        plan = json.loads(schedule_path.read_text(encoding='utf-8'))
        if plan['total_optimizer_steps'] != args.max_iters or plan['batch_size'] != args.batch * args.gpus:
            raise ValueError('B2 schedule step count/global batch mismatch with GFL run')
        tv2_schedule_path = str(schedule_path)
    val_ann = ann / 'instances_val.json'
    if args.subset_val:
        val_ann = subset_coco(val_ann, run_dir / 'val_subset.json', args.subset_val)
    load_from = args.load_from
    if load_from == 'auto':
        load_from = str(find_input_file(args.ckpt_glob))
    key = f'train:{args.run_name}'
    LOG['stages'][key] = {'status': 'running', 'train_anns': train_anns, 'load_from': load_from}
    if tv2_schedule_path:
        LOG['stages'][key]['tv2_schedule'] = tv2_schedule_path
    cfg = run_dir / 'config.py'
    sh(f'{VPY} {CODE}/kaggle/make_config.py --out {cfg} --train-ann {",".join(train_anns)} '
       f'--train-img {",".join(train_imgs)} --val-ann {val_ann} --val-img {imgs["val"]} --epochs {args.epochs} '
       f'--max-iters {args.max_iters} --batch {args.batch} --workers {args.workers} --lr-per-img {args.lr_per_img} '
       f'--seed {args.seed} --gpus {args.gpus} --load-from "{load_from}" --val-interval {args.val_interval} '
       f'--assigner-iou {args.assigner_iou} --nwd-c {args.nwd_c} --neck {args.neck} '
        + (f'--tv2-schedule "{tv2_schedule_path}"' if tv2_schedule_path else ''), 'config')
    tools = mm_tools()
    amp = '--amp' if args.gpus > 0 else ''
    env = dict(os.environ, PYTHONPATH=str(CODE), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    wd = run_dir / 'work'
    t0 = time.time()
    if args.gpus > 1:
        cmd = (f'{VPY} -m torch.distributed.run --nproc_per_node={args.gpus} --master_port=29511 '
               f'{tools}/train.py {cfg} --work-dir {wd} --launcher pytorch {amp}')
    else:
        cmd = f'{VPY} {tools}/train.py {cfg} --work-dir {wd} {amp}'
    LOG['stages'][key]['cmd'] = cmd
    save_log()
    sh(cmd, f'train_{args.run_name}', env=env, timeout=args.timeout_hours * 3600)
    train_s = round(time.time() - t0, 1)
    rows = [json.loads(l) for f in wd.rglob('scalars.json') for l in f.read_text().splitlines()]
    metrics = [r for r in rows if any(k.startswith('coco/') for k in r)]
    times = [r['time'] for r in rows if 'time' in r and 'loss' in r]
    mem = [r['memory'] for r in rows if 'memory' in r]
    res = {'train_seconds_including_eval': train_s, 'val_metrics': metrics,
           'median_iter_time_s': (sorted(times)[len(times) // 2] if times else None),
           'max_memory_mb': max(mem) if mem else None, 'iterations_logged': len(times),
           'train_anns': train_anns, 'val_ann': str(val_ann), 'load_from': load_from}
    (run_dir / 'metrics.json').write_text(json.dumps(res, indent=2))
    LOG['stages'][key].update(**{k: v for k, v in res.items() if k != 'val_metrics'},
                              last_val=metrics[-1] if metrics else None)
    last = last_checkpoint(wd)
    for c in list(wd.glob('epoch_*.pth')) + list(wd.glob('iter_*.pth')):
        if c != last:
            c.unlink()


def stage_predict(args):
    """Run a trained detector on splits; save COCO-format detections + COCO metrics."""
    ann = find_ann_dir()
    imgs = image_dirs()
    run_dir = WORK / 'runs' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.checkpoint == 'last':
        ckpt = last_checkpoint(run_dir / 'work')
    elif args.checkpoint == 'auto':
        ckpt = find_input_file(args.ckpt_glob)
    else:
        ckpt = Path(args.checkpoint)
    if ckpt is None:
        raise FileNotFoundError('no checkpoint to predict with')
    out = {}
    for sp in args.predict_split.split(','):
        img_dir = imgs['train'] if sp.startswith('train') else imgs[sp]
        pdir = run_dir / f'pred_{sp}'
        pdir.mkdir(parents=True, exist_ok=True)
        cfg = pdir / 'config.py'
        sh(f'{VPY} {CODE}/kaggle/make_config.py --out {cfg} --train-ann {ann}/instances_train_fit.json '
           f'--train-img {imgs["train"]} --val-ann {ann}/instances_val.json --val-img {imgs["val"]} '
           f'--test-ann {ann}/instances_{sp}.json --test-img {img_dir} --outfile-prefix {pdir}/{sp} '
           f'--gpus {max(1, args.gpus)} --workers {args.workers}', 'config')
        env = dict(os.environ, PYTHONPATH=str(CODE))
        sh(f'{VPY} {mm_tools()}/test.py {cfg} {ckpt} --work-dir {pdir}/work', f'predict_{args.run_name}_{sp}', env=env)
        res = [json.loads(f.read_text()) for f in sorted((pdir / 'work').rglob('*.json'))
               if f.parent.name != 'vis_data' and f.name[0].isdigit()]
        out[sp] = {'checkpoint': str(ckpt), 'detections': str(pdir / f'{sp}.bbox.json'),
                   'metrics': res[-1] if res else None}
        if sp == 'train_monitor':  # ③: out-of-sample error table on TRAIN-MONITOR
            from src import eada
            mon = json.loads((ann / 'instances_train_monitor.json').read_text())
            dets = json.loads((pdir / f'{sp}.bbox.json').read_text())
            tab = eada.error_table(mon, dets)
            e, e_bar = eada.smoothed_error(tab['cells'])
            ser = lambda d: {'_'.join(map(str, k)): dict(v) for k, v in sorted(d.items())}
            (run_dir / 'eada_errors.json').write_text(json.dumps(
                {'e_bar': e_bar, 'e_smoothed': {f'{k[0]}_{k[1]}': v for k, v in sorted(e.items())},
                 'cells': ser(tab['cells']), 'cells_density': ser(tab['cells_density']),
                 'score_thr': 0.3, 'prior_strength_k': 10}, indent=1))
            out[sp]['eada_e_bar'] = e_bar
    LOG['stages'][f'predict:{args.run_name}'] = out
    (run_dir / 'predict_metrics.json').write_text(json.dumps(out, indent=2))


def stage_gen(args):
    """Region selection on real TRAIN-FIT labels (GEOMETRY table) + synthetic mosaic sets. CPU only."""
    from src.generator import InstanceBank, build_mosaics
    from src import eada
    ann = find_ann_dir()
    imgs = image_dirs()
    fit_path = ann / 'instances_train_fit.json'
    fit = json.loads(fit_path.read_text())
    rdir = WORK / 'regions'
    err_arg = f'--errors "{find_input_file(args.errors_json)}"' if args.errors_json else ''
    sh(f'"{sys.executable}" "{CODE}/scripts/run_region_ablation.py" --coco "{fit_path}" --out "{rdir}" '
       f'--methods {args.region_methods} --budget {args.n_mosaics * 15} {err_arg}', 'gen_regions')
    LOG['stages']['gen'] = {'regions': json.loads((rdir / 'summary.json').read_text())['methods']}
    save_log()
    if not args.gen_sets:
        return
    bank = InstanceBank(fit, imgs['train'])
    pi = eada.natural_pi(fit)
    e = None
    if args.errors_json:
        e_raw = json.loads(find_input_file(args.errors_json).read_text())
        e = {tuple(map(int, k.split('_'))): v for k, v in e_raw['e_smoothed'].items()}
    sets = {}
    for spec in args.gen_sets.split(','):  # name:region_method:paste_mode
        name, method, mode = spec.split(':')
        p = pi if mode == 'static' else eada.allocate(pi, e, mode)
        plan = eada.paste_plan(p, args.n_mosaics, args.paste_per_mosaic, seed=args.seed)
        regions = json.loads((rdir / f'selected_regions_{method}.json').read_text())
        t0 = time.time()
        r = build_mosaics(regions, fit, imgs['train'], str(WORK / 'syn' / name), n_mosaics=args.n_mosaics,
                          paste_plan=plan, bank=bank, seed=args.seed, name=name)
        r['seconds'] = round(time.time() - t0, 1)
        r['paste_distribution'] = {f'{g[0]}_{g[1]}': round(v, 5) for g, v in sorted(p.items())}
        sets[name] = r
        LOG['stages']['gen']['sets'] = sets
        save_log()


def stage_tiles(args):
    """Slicing-aided fine-tuning data: 2x2/20% tiles per TRAIN image (random or SAGE-guided, src.tiles). CPU only."""
    ann = find_ann_dir()
    imgs = image_dirs()
    anns = ','.join(str(ann / f'instances_{sp}.json') for sp in args.train_split.split('+'))
    out = SCRATCH / 'syn' / args.tiles_name
    if out.exists():
        shutil.rmtree(out)
    err_flag = ''
    if args.tiles_select == 'sage':
        ep = Path(args.errors_json) if args.errors_json and Path(args.errors_json).exists() else (
            CODE / 'experiments' / 'tv1' / 'eada_errors_r0fit.json'
            if (CODE / 'experiments' / 'tv1' / 'eada_errors_r0fit.json').exists()
            else find_input_file(args.errors_json or '*eada_errors*.json'))
        err_flag = f'--errors "{ep}"'
    sh(f'cd {CODE} && "{sys.executable}" -m src.tiles --ann {anns} --img-dir {imgs["train"]} --out {out} '
       f'--per-image {args.tiles_per_image} --min-vis {args.tiles_min_vis} --seed {args.seed} '
       f'--select {args.tiles_select} --cut-policy {args.tiles_cut_policy} --rho {args.tiles_rho} {err_flag}',
       f'tiles_{args.tiles_name}', env=dict(os.environ, PYTHONPATH=str(CODE)))
    d = json.loads((out / 'instances.json').read_text())
    LOG['stages'][f'tiles:{args.tiles_name}'] = {
        'images': len(d['images']), 'annotations': len(d['annotations']),
        'positives': sum(1 for a in d['annotations'] if not a['iscrowd']),
        'select': args.tiles_select, 'cut_policy': args.tiles_cut_policy,
        'min_vis': args.tiles_min_vis, 'rho': args.tiles_rho}


def _parse_infer_mode(mode_spec: str):
    """Map mode aliases like 'sliced_noedge', 'sliced_wbf', 'sliced_nmm' to (mode, edge_margin, merge)."""
    if mode_spec == 'full':
        return 'full', 2.0, 'nms'
    if mode_spec == 'sliced':
        return 'sliced', 2.0, 'nms'
    if mode_spec == 'sliced_noedge':
        return 'sliced', -1.0, 'nms'
    if mode_spec == 'sliced_nmm':
        return 'sliced', 2.0, 'nmm'
    if mode_spec == 'sliced_wbf':
        return 'sliced', 2.0, 'wbf'
    raise ValueError(f'unknown infer mode: {mode_spec}')


def _infer_overrides(args):
    """Optional protocol overrides (e.g. UAVGen: NMS 0.5, score 0.05, 3000 boxes/img). Empty = historic defaults."""
    out = []
    for flag, val in (('--model-nms', args.infer_model_nms), ('--score-thr', args.infer_score_thr),
                      ('--raw-max-per-img', args.infer_raw_max), ('--keep', args.infer_keep),
                      ('--nms-iou', args.infer_merge_nms)):
        if val is not None:
            out += [flag, str(val)]
    return out


def stage_infer(args):
    """Inference-only evaluation of finished checkpoints (attached kernel outputs): full image vs sliced (SAHI-style),
    each scored at 100 and 500 detections per image. Two GPUs = two image shards in parallel."""
    need = [f'instances_{sp}.json' for sp in args.infer_splits.split(',')]
    if os.environ.get('SAGE_ANN_DIR') or os.environ.get('SAGE_STRICT_INPUTS') == '1':
        ann = find_ann_dir()
        if not all((ann / n).is_file() for n in need):
            raise FileNotFoundError(f'missing evaluation annotations in {ann}: {need}')
    else:
        cands = sorted({Path(r) for r, _, fs in os.walk(INPUT) if all(n in fs for n in need)})
        if not cands:
            raise FileNotFoundError(f'no annotation dir with {need}')
        ann = cands[0]
    imgs = image_dirs()
    n_gpu = max(1, args.gpus)
    out_all = LOG['stages'].setdefault('infer', {})
    for spec in args.models.split(','):
        name, pattern = spec.split('=', 1)
        ckpt = find_input_file(pattern)
        for sp in args.infer_splits.split(','):
            rdir = WORK / 'infer' / name / sp
            rdir.mkdir(parents=True, exist_ok=True)
            cfg = rdir / 'config.py'
            sh(f'{VPY} {CODE}/kaggle/make_config.py --out {cfg} --train-ann {ann}/instances_train_fit.json '
               f'--train-img {imgs["train"]} --val-ann {ann}/instances_{sp}.json --val-img {imgs[sp]} '
               f'--gpus 1 --workers 0 --neck {args.neck}', 'config')
            for mode_spec in args.infer_modes.split(','):
                base_mode, edge_margin, merge_mode = _parse_infer_mode(mode_spec)
                t0 = time.time()
                procs = []
                for g in range(n_gpu):
                    env = dict(os.environ, PYTHONPATH=str(CODE), CUDA_VISIBLE_DEVICES=str(g), MPLBACKEND='Agg')
                    cmd = [str(VPY), '-m', 'src.sliced_infer', '--config', str(cfg), '--checkpoint', str(ckpt),
                           '--ann', f'{ann}/instances_{sp}.json', '--img-dir', imgs[sp],
                           '--out', str(rdir / f'{mode_spec}.part{g}.json'), '--mode', base_mode,
                           '--shard', f'{g}/{n_gpu}', '--grid', str(args.slice_grid),
                           '--overlap', str(args.slice_overlap), '--edge-margin', str(edge_margin),
                           '--merge', merge_mode] + _infer_overrides(args)
                    logf = open(WORK / 'logs' / f'infer_{name}_{sp}_{mode_spec}_{g}.log', 'w')
                    procs.append((subprocess.Popen(cmd, env=env, cwd=str(CODE), stdout=logf,
                                                   stderr=subprocess.STDOUT), logf))
                codes = [p.wait() for p, _ in procs]
                for _, f in procs:
                    f.close()
                if any(codes):
                    raise RuntimeError(f'sliced_infer failed {name}/{sp}/{mode_spec}: exit codes {codes}')
                dets = []
                for g in range(n_gpu):
                    dets += json.loads((rdir / f'{mode_spec}.part{g}.json').read_text())
                    (rdir / f'{mode_spec}.part{g}.json').unlink()
                (rdir / f'{mode_spec}.bbox.json').write_text(json.dumps(dets))
                sh(f'cd {CODE} && {VPY} -m src.eval_maxdets --ann {ann}/instances_{sp}.json '
                   f'--dets {rdir}/{mode_spec}.bbox.json --k 100,500 --out {rdir}/{mode_spec}.metrics.json', 'eval',
                   env=dict(os.environ, PYTHONPATH=str(CODE)))
                out_all[f'{name}/{sp}/{mode_spec}'] = {
                    'checkpoint': str(ckpt), 'seconds': round(time.time() - t0, 1),
                    'metrics': json.loads((rdir / f'{mode_spec}.metrics.json').read_text())}
                save_log()


def stage_tv2prep(args):
    """Build deterministic TV2 B2 schedule and/or B1-v2 box-only synthetic COCO on Kaggle."""
    import hashlib
    sys.path.insert(0, str(CODE / 'src'))
    from sage_uav.mixing import build_schedule
    out = {}
    if args.tv2_prep_mode:
        if args.tv2_manifest == 'auto_coco':
            if args.tv2_prep_mode not in ('fixed', 'curriculum_only', 'cooloff', 'real_only'):
                raise ValueError('auto_coco uses neutral placeholders, not measured quality; attach an audited manifest')
            ann = find_ann_dir()
            real_coco = json.loads((ann / f'instances_{args.train_split}.json').read_text(encoding='utf-8'))
            syn_name = args.synthetic.split(',')[0]
            syn_path = find_input_file(f'syn/{syn_name}/instances.json')
            syn_coco = json.loads(syn_path.read_text(encoding='utf-8'))
            m = {
                'real_image_ids': [str(im['id']) for im in real_coco['images']],
                'synthetic': [
                    dict(image_id=str(im['id']), origin='synthetic', source_split=args.train_split,
                         source_image_ids=[str(im['id'])], label_quality=1.0, consistency=1.0, class_balance=1.0)
                    for im in syn_coco['images']
                ],
            }
        else:
            try:
                mpath = find_input_file(args.tv2_manifest)
            except FileNotFoundError:
                mpath = find_input_file(Path(args.tv2_manifest).name)
            m = json.loads(mpath.read_text(encoding='utf-8'))
        syn = m.get('synthetic') or []
        if not syn:
            raise ValueError(f'No synthetic entries for {args.tv2_manifest}')
        sched = build_schedule(
            m['real_image_ids'], syn,
            epochs=args.tv2_epochs, steps_per_epoch=args.tv2_steps,
            batch_size=args.tv2_batch_size, mode=args.tv2_prep_mode,
            min_quality=args.tv2_min_quality, fixed_ratio=args.tv2_fixed_ratio,
            seed=args.seed,
        )
        sdir = WORK / 'tv2' / 'schedules' / args.tv2_prep_mode
        sdir.mkdir(parents=True, exist_ok=True)
        spath = sdir / 'schedule.json'
        raw = json.dumps(sched, ensure_ascii=False).encode('utf-8')
        spath.write_bytes(raw)
        used = {r['image_id']: r['times_selected'] for r in sched['quality_weights'] if r['times_selected'] > 0}
        out['schedule'] = {
            'path': str(spath), 'mode': args.tv2_prep_mode, 'sha256': hashlib.sha256(raw).hexdigest(),
            'quality_origin': 'neutral_placeholder_not_teacher_audit' if args.tv2_manifest == 'auto_coco' else 'provided_manifest_not_independently_verified',
            'total_optimizer_steps': sched['total_optimizer_steps'],
            'synthetic_sample_budget': sched['synthetic_sample_budget'],
            'quality_eligible': sched['quality_eligible'],
            'unique_synthetic_used': len(used),
            'max_repeat': max(used.values()) if used else 0,
            'epoch_summary': sched['epoch_summary'],
        }
    if args.tv2_b1_mode:
        r1_path = find_input_file(f'syn/{args.tv2_b1_source}/instances.json')
        r1_raw = r1_path.read_bytes()
        r1_sha = hashlib.sha256(r1_raw).hexdigest()
        try:
            adj_path = find_input_file(f'tv2_assets/b1v2_adjust_{args.tv2_b1_mode}.json')
        except FileNotFoundError:
            adj_path = find_input_file(f'b1v2_adjust_{args.tv2_b1_mode}.json')
        adj = json.loads(adj_path.read_text(encoding='utf-8'))
        if adj.get('expected_r1_sha256') and adj['expected_r1_sha256'] != r1_sha:
            raise ValueError(f'R1 SHA256 mismatch: got {r1_sha}, expected {adj["expected_r1_sha256"]}')
        coco = json.loads(r1_raw.decode('utf-8'))
        edits = adj['edits']
        applied = 0
        for ann in coco['annotations']:
            k = str(ann['id'])
            if k in edits:
                if ann.get('iscrowd'):
                    raise ValueError(f'Refuse to edit crowd annotation {k}')
                x, y, w, h = map(float, edits[k])
                if w <= 0 or h <= 0 or x < 0 or y < 0:
                    raise ValueError(f'Invalid adjusted bbox for {k}: {edits[k]}')
                ann['bbox'] = [x, y, w, h]
                ann['area'] = round(w * h, 4)
                applied += 1
        if applied != int(adj['adjusted_count']):
            raise ValueError(f'Applied {applied} != expected {adj["adjusted_count"]}')
        syn_name = args.tv2_b1_out or f'{args.tv2_b1_source}_b1v2_{args.tv2_b1_mode}'
        odir = SCRATCH / 'syn' / syn_name
        odir.mkdir(parents=True, exist_ok=True)
        out_raw = json.dumps(coco, ensure_ascii=False).encode('utf-8')
        (odir / 'instances.json').write_bytes(out_raw)
        img_link = odir / 'images'
        if not img_link.exists():
            img_link.symlink_to((r1_path.parent / 'images').resolve(), target_is_directory=True)
        out['b1v2'] = {
            'syn_name': syn_name, 'mode': args.tv2_b1_mode, 'applied': applied,
            'images': len(coco['images']), 'annotations': len(coco['annotations']),
            'r1_sha256': r1_sha, 'out_sha256': hashlib.sha256(out_raw).hexdigest(),
        }
        (WORK / 'tv2').mkdir(parents=True, exist_ok=True)
        (WORK / 'tv2' / f'b1v2_{args.tv2_b1_mode}_summary.json').write_text(
            json.dumps(out['b1v2'], indent=2), encoding='utf-8')
    LOG['stages']['tv2prep'] = out


STAGES = {'prep': stage_prep, 'env': stage_env, 'train': stage_train, 'predict': stage_predict, 'gen': stage_gen,
          'infer': stage_infer, 'tiles': stage_tiles, 'tv2prep': stage_tv2prep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='prep')
    ap.add_argument('--run-name', default='smoke')
    ap.add_argument('--train-split', default='train_fit', help="e.g. train_fit or train_fit+train_monitor")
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
    ap.add_argument('--load-from', default='', help="'' | path | auto (search --ckpt-glob under input)")
    ap.add_argument('--ckpt-glob', default='runs/R0_fit/work/*.pth')
    ap.add_argument('--synthetic', default='', help='comma list of synthetic set names (syn/<name>)')
    ap.add_argument('--tv2-schedule', default='', help='Exact B2 schedule.json (requires max-iters)')
    ap.add_argument('--tv2-prep-mode', default='', help='tv2prep: fixed|quality_only|curriculum_only|full|cooloff; SN-SCS via explicit --tv2-schedule')
    ap.add_argument('--tv2-manifest', default='tv2_assets/manifest_r1_full.json')
    ap.add_argument('--tv2-epochs', type=int, default=12)
    ap.add_argument('--tv2-steps', type=int, default=809)
    ap.add_argument('--tv2-batch-size', type=int, default=8)
    ap.add_argument('--tv2-min-quality', type=float, default=0.480178)
    ap.add_argument('--tv2-fixed-ratio', type=float, default=0.30)
    ap.add_argument('--tv2-b1-mode', default='', help='tv2prep: full|lr_proxy|scale_only|stability_only')
    ap.add_argument('--tv2-b1-source', default='R1')
    ap.add_argument('--tv2-b1-out', default='')
    ap.add_argument('--checkpoint', default='last', help='last | auto | path (predict stage)')
    ap.add_argument('--predict-split', default='train_monitor,val')
    ap.add_argument('--region-methods', default='random,density,tiny,scfrs')
    ap.add_argument('--gen-sets', default='R1:random:static,A1_1:density:static,A1_2:tiny:static,A1_3:scfrs:static')
    ap.add_argument('--n-mosaics', type=int, default=750)
    ap.add_argument('--paste-per-mosaic', type=int, default=10)
    ap.add_argument('--errors-json', default='')
    ap.add_argument('--assigner-iou', default='iou', choices=['iou', 'nwd'])
    ap.add_argument('--nwd-c', type=float, default=28.0)
    ap.add_argument('--neck', default='p3', choices=['p3', 'p2'])
    ap.add_argument('--timeout-hours', type=float, default=11.0)
    ap.add_argument('--models', default='', help='infer stage: name=glob,... e.g. A1_1=runs/A1_1/work/*.pth')
    ap.add_argument('--infer-splits', default='val')
    ap.add_argument('--infer-modes', default='full,sliced')
    ap.add_argument('--slice-grid', type=int, default=2)
    ap.add_argument('--slice-overlap', type=float, default=0.2)
    ap.add_argument('--infer-model-nms', type=float, default=None)
    ap.add_argument('--infer-score-thr', type=float, default=None)
    ap.add_argument('--infer-raw-max', type=int, default=None)
    ap.add_argument('--infer-keep', type=int, default=None)
    ap.add_argument('--infer-merge-nms', type=float, default=None)
    ap.add_argument('--tiles-per-image', type=int, default=1)
    ap.add_argument('--tiles-min-vis', type=float, default=0.5)
    ap.add_argument('--tiles-name', default='TILES')
    ap.add_argument('--tiles-select', choices=['random', 'density', 'sage'], default='random')
    ap.add_argument('--tiles-cut-policy', choices=['iscrowd', 'naive'], default='iscrowd')
    ap.add_argument('--tiles-rho', type=float, default=0.25)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    prev = WORK / 'run_log.json'
    if prev.exists():  # several runner invocations in one kernel: keep earlier stages
        old = json.loads(prev.read_text(encoding='utf-8'))
        LOG['stages'].update(old.get('stages', {}))
        LOG['previous_args'] = old.get('previous_args', []) + [old.get('args')]
    LOG['args'] = vars(args)
    failed = set()
    for st in args.stages.split(','):
        key = f'{st}:{args.run_name}' if st in ('train', 'predict') else st
        if failed and (st in ('train', 'predict') or os.environ.get('SAGE_STRICT_INPUTS') == '1'):
            LOG['stages'][key] = {'status': 'skipped (earlier failure)'}
            continue
        t0 = time.time()
        try:
            if st in ('train', 'predict', 'infer') and args.gpus < 0:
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
    if failed and os.environ.get('SAGE_STRICT_INPUTS') == '1':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
