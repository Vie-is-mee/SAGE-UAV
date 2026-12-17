"""Reusable Modal GPU trainer & smoke benchmarker for CS331 SAGE-UAV V3.

Supports:
  - Branches: `hr` (stock FPN), `carafe` (FPN_CARAFE_AMP), `p2` (FPN P2-P7), `carafe_p2` (FPN_CARAFE_AMP P2-P7)
  - Modes:
      `smoke`: 100-iter real-data timing & VRAM benchmark on TILES_DENS @ 2000x1200 (no VAL eval)
      `train`: full training (4854 or 9708 iters, seed 2026 or 2027) + 6-mode VAL eval
               (`standard`, `large`, `large_soft` x `full`, `sliced`, @100 & @500)
  - GPUs: `A100-40GB`, `A100-80GB`, `L40S` (all single-GPU batch=8 == exact 2xT4 batch=4x2 because
          ResNet50 uses frozen BN `norm_eval=True` and FPN/GFLHead use batch-independent GroupNorm)

Guardrails:
  - Requires `MODAL_PROFILE=anvi23052006` and `RUN_MODAL_V3=yes`.
  - Uses persistent Modal Volume `cs331-sage-v3` for pinned datasets, checkpoints, and saved run outputs.
  - NEVER evaluates `test-dev` inside training runs (test-dev gate stays strictly locked).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V3_DIR = ROOT / 'kaggle/v3'

K09_S2026_SHA = 'b865c8c86ac7baef76f0d7132c67ada7c1b7a4d257a79ca1e2af09ed7e145c8e'
A1_S2027_SHA = '3a8c06bcd2fb0a7861bdb9534d172c6c17c26d8529c90e26a566aa1f2257e30c'
TILES_EXPECTED = {2026: (6471, 193220), 2027: (6471, 193263)}
GPU_HOURLY_USD = {'A100-40GB': 2.10, 'A100-80GB': 2.50, 'L40S': 1.95}


def patch_make_config_str(s: str, branch: str, save_milestones: bool) -> str:
    assert s.count('scale=(1333, 800)') == 1
    s = s.replace('scale=(1333, 800)', 'scale=(2000, 1200)')
    imports = []
    extra_lines = []
    if branch in ('carafe', 'carafe_p2'):
        imports.append('src.gfl_v2_head')
    if save_milestones:
        imports.append('src.milestone_ckpt')
    if imports:
        extra_lines.append(f'lines.append("custom_imports = dict(imports={imports!r}, allow_failed_imports=False)")\n')
    if save_milestones:
        extra_lines.append('lines.append("custom_hooks = [dict(type=\'MilestoneCheckpointHook\', milestones=[4854, 6472, 8899])]")\n')

    if branch == 'hr':
        pass
    elif branch == 'carafe':
        extra_lines.append(
            'lines.append("model[\'neck\'] = dict(_delete_=True, type=\'FPN_CARAFE_AMP\', '
            'in_channels=[256, 512, 1024, 2048], out_channels=256, start_level=1, num_outs=5, '
            'upsample_cfg=dict(type=\'carafe\', up_kernel=5, up_group=1, encoder_kernel=3, '
            'encoder_dilation=1, compressed_channels=64))")\n'
        )
    elif branch == 'p2':
        extra_lines.append(
            'lines.append("model.update(neck=dict(start_level=0, num_outs=6), '
            'bbox_head=dict(num_classes=10, anchor_generator=dict(strides=[4, 8, 16, 32, 64, 128])))")\n'
        )
    elif branch == 'carafe_p2':
        extra_lines.append(
            'lines.append("model[\'neck\'] = dict(_delete_=True, type=\'FPN_CARAFE_AMP\', '
            'in_channels=[256, 512, 1024, 2048], out_channels=256, start_level=0, num_outs=6, '
            'upsample_cfg=dict(type=\'carafe\', up_kernel=5, up_group=1, encoder_kernel=3, '
            'encoder_dilation=1, compressed_channels=64))")\n'
        )
        extra_lines.append(
            'lines.append("model[\'bbox_head\'].update(num_classes=10, '
            'anchor_generator=dict(type=\'AnchorGenerator\', ratios=[1.0], octave_base_scale=8, '
            'scales_per_octave=1, strides=[4, 8, 16, 32, 64, 128]))")\n'
        )
    else:
        raise ValueError(branch)

    if extra_lines:
        inject = ''.join(extra_lines)
        assert 'with open(a.out,' in s
        s = s.replace('with open(a.out,', inject + 'with open(a.out,', 1)
    compile(s, f'make_config_modal_{branch}.py', 'exec')
    return s


def patch_sliced_infer_str(s: str) -> str:
    hook_init = """    import os
    from mmengine.utils import import_modules_from_strings
    if cfg.get('custom_imports', None):
        import_modules_from_strings(**cfg.custom_imports)
    resize, = [x for x in cfg.test_dataloader.dataset.pipeline if x.type == 'Resize']
    assert tuple(resize.scale) == (1333, 800)
    if os.environ.get('TV1_LARGE') == '1':
        resize.scale = (2000, 1200)
    if os.environ.get('TV1_SOFT') == '1':
        cfg.model.test_cfg.nms = dict(type='soft_nms', method='gaussian', sigma=0.5, iou_threshold=0.6, min_score=0.001)
    print('TV1 eval resize', resize.scale, 'nms', cfg.model.test_cfg.nms, flush=True)
    model = init_detector("""
    assert '    model = init_detector(' in s
    s = s.replace('    model = init_detector(', hook_init, 1)

    old_merge = """            if a.merge == 'nms':
                _, keep = batched_nms(boxes, scores, labels, dict(type='nms', iou_threshold=a.nms_iou))
                boxes, scores, labels = boxes[keep], scores[keep], labels[keep]"""
    new_merge = """            if a.merge == 'nms':
                if os.environ.get('TV1_SOFT') == '1':
                    dets_s, keep = batched_nms(boxes.cpu(), scores.cpu(), labels.cpu(), dict(type='soft_nms', method='gaussian', sigma=0.5, iou_threshold=a.nms_iou, min_score=0.001))
                    boxes, scores, labels = dets_s[:, :4].to(boxes.device), dets_s[:, 4].to(scores.device), labels[keep.to(labels.device)]
                else:
                    _, keep = batched_nms(boxes, scores, labels, dict(type='nms', iou_threshold=a.nms_iou))
                    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]"""
    assert old_merge in s
    s = s.replace(old_merge, new_merge, 1)
    compile(s, 'sliced_infer_modal.py', 'exec')
    return s


def build_code_payload(branch: str, save_milestones: bool) -> dict[str, str]:
    payload = {}
    for p in [*sorted((ROOT / 'src').glob('*.py')), ROOT / 'kaggle/make_config.py']:
        s = p.read_text(encoding='utf-8-sig')
        if p.name == 'make_config.py':
            s = patch_make_config_str(s, branch, save_milestones)
        elif p.name == 'sliced_infer.py':
            s = patch_sliced_infer_str(s)
        else:
            compile(s, str(p), 'exec')
        payload[p.relative_to(ROOT).as_posix()] = s
    for extra in ('gfl_v2_head.py', 'milestone_ckpt.py', 'warm.py'):
        ep = V3_DIR / extra
        es = ep.read_text(encoding='utf-8-sig')
        compile(es, str(ep), 'exec')
        payload[f'src/{extra}'] = es
    return payload


def _remote_worker(params: dict, commit_fn=None) -> dict:
    """Runs inside Modal GPU container with /vol mounted to cs331-sage-v3."""
    import hashlib
    import json
    import os
    import shutil
    import subprocess
    import sys
    import tarfile
    import time
    import zipfile
    from pathlib import Path
    import torch
    import mmdet

    t_wall0 = time.time()
    vol = Path('/vol')
    work = Path('/tmp/sage_modal_work')
    code = work / 'code'
    data_dir = work / 'data'
    if work.exists():
        shutil.rmtree(work)
    code.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    # 1. Write code payload
    for rel, text in params['payload'].items():
        p = code / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')
    sys.path.insert(0, str(code))

    # 2. Verify GPU & starting checkpoint SHA-256
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
    seed = int(params['seed'])
    ck_rel = 'ckpts/A1_1/iter_9708.pth' if seed == 2026 else 'ckpts/A1_1_s2027/iter_9708.pth'
    expected_sha = params['expected_start_sha']
    src_ck = vol / ck_rel
    assert src_ck.is_file(), f'Missing checkpoint on volume: {src_ck}'
    actual_sha = hashlib.sha256(src_ck.read_bytes()).hexdigest()
    assert actual_sha == expected_sha, f'Checkpoint SHA mismatch: {actual_sha} != {expected_sha}'
    local_ck = work / 'start.pth'
    shutil.copyfile(src_ck, local_ck)

    branch = params['branch']
    if branch in ('p2', 'carafe_p2'):
        # Remap K09 weights by physical stride so P3..P7 keep K09 weights and only P2 is new
        from src.warm import remap
        raw_sd = torch.load(local_ck, map_location='cpu')['state_dict']
        mapped_sd = remap(raw_sd)
        torch.save({'state_dict': mapped_sd}, local_ck)
        print(f'[Modal] Remapped P2 stride weights: {len(mapped_sd)} tensors', flush=True)

    # 3. Extract VisDrone (train + val ONLY, never test-dev) and ds_khiem_v1 onto fast local NVMe
    t_ext0 = time.time()
    with tarfile.open(vol / 'data/ds_khiem_v1.tar', 'r') as tf:
        tf.extractall(data_dir)
    vis_zip = vol / 'data/visdrone-dataset.zip'
    with zipfile.ZipFile(vis_zip, 'r') as zf:
        members = [
            m for m in zf.namelist()
            if ('DET-train/images/' in m or 'DET-val/images/' in m) and m.lower().endswith('.jpg')
        ]
        zf.extractall(data_dir / 'visdrone', members=members)
    train_img_dir = next(p for p in (data_dir / 'visdrone').rglob('images') if 'DET-train' in str(p) and p.is_dir())
    val_img_dir = next(p for p in (data_dir / 'visdrone').rglob('images') if 'DET-val' in str(p) and p.is_dir())
    assert len(list(train_img_dir.glob('*.jpg'))) == 6471
    assert len(list(val_img_dir.glob('*.jpg'))) == 548
    print(f'[Modal] Extracted data in {time.time() - t_ext0:.1f}s | gpu={gpu_name} ({gpu_total_mb} MB)', flush=True)

    # 4. Build exact deterministic TILES_DENS on fast local NVMe
    t_tile0 = time.time()
    tiles_dir = data_dir / 'syn/TILES_DENS'
    ann_dir = data_dir / 'coco'
    env = dict(os.environ, PYTHONPATH=str(code), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    subprocess.run([
        sys.executable, '-m', 'src.tiles',
        '--ann', f'{ann_dir}/instances_train_fit.json,{ann_dir}/instances_train_monitor.json',
        '--img-dir', str(train_img_dir),
        '--out', str(tiles_dir),
        '--per-image', '1', '--min-vis', '0.5', '--seed', str(seed),
        '--select', 'density', '--cut-policy', 'iscrowd', '--rho', '0.25',
    ], cwd=str(code), env=env, check=True)
    td = json.loads((tiles_dir / 'instances.json').read_text(encoding='utf-8'))
    n_tiles = len(td['images'])
    n_pos = sum(1 for a in td['annotations'] if not a['iscrowd'])
    exp_tiles, exp_pos = params['expected_tiles']
    assert (n_tiles, n_pos) == (exp_tiles, exp_pos), f'TILES_DENS mismatch: {(n_tiles, n_pos)} != {(exp_tiles, exp_pos)}'
    print(f'[Modal] TILES_DENS s{seed} verified ({n_tiles}, {n_pos}) in {time.time() - t_tile0:.1f}s', flush=True)

    # 5. Build MMDetection config (single-GPU batch=8 => exact effective batch 8, lr=0.005)
    run_dir = work / 'runs/DENS'
    wd = run_dir / 'work'
    run_dir.mkdir(parents=True)
    cfg_path = run_dir / 'config.py'
    train_anns = [
        f'{ann_dir}/instances_train_fit.json',
        f'{ann_dir}/instances_train_monitor.json',
        f'{data_dir}/syn/A1_1/instances.json',
        f'{tiles_dir}/instances.json',
    ]
    train_imgs = [str(train_img_dir), str(train_img_dir), f'{data_dir}/syn/A1_1/images', f'{tiles_dir}/images']
    max_iters = int(params['max_iters'])
    batch_size = int(params['batch'])
    workers = int(params['workers'])
    lr_per_img = 0.01 / 16.0  # batch=8 * gpus=1 -> lr=0.005 (exact match to Kaggle 4x2 T4)

    subprocess.run([
        sys.executable, str(code / 'kaggle/make_config.py'),
        '--out', str(cfg_path),
        '--train-ann', ','.join(train_anns),
        '--train-img', ','.join(train_imgs),
        '--val-ann', f'{ann_dir}/instances_val.json',
        '--val-img', str(val_img_dir),
        '--max-iters', str(max_iters),
        '--val-interval', str(max_iters if params['mode'] == 'train' else max_iters + 100),
        '--batch', str(batch_size),
        '--workers', str(workers),
        '--lr-per-img', str(lr_per_img),
        '--seed', str(seed),
        '--gpus', '1',
        '--load-from', str(local_ck),
    ], env=env, check=True)

    # 6. Train with AMP
    tools_dir = Path(mmdet.__file__).parent / '.mim/tools'
    t_tr0 = time.time()
    subprocess.run([
        sys.executable, str(tools_dir / 'train.py'), str(cfg_path),
        '--work-dir', str(wd), '--amp',
    ], env=env, check=True)
    train_s = round(time.time() - t_tr0, 1)

    # Parse training scalars
    scalars = []
    for f in sorted(wd.rglob('scalars.json')):
        for line in f.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                if 'loss' in row and 'iter' in row:
                    scalars.append(row)
    assert scalars, 'No scalars logged during training'
    assert all(torch.isfinite(torch.tensor(float(r['loss']))) for r in scalars), 'Non-finite loss!'
    steady = [r['time'] for r in scalars if r['iter'] >= 40 and 'time' in r]
    if not steady:
        steady = [r['time'] for r in scalars if 'time' in r]
    steady_sorted = sorted(steady)
    med_iter = float(steady_sorted[len(steady_sorted) // 2])
    mean_iter = float(sum(steady) / len(steady))
    max_mem_mb = max(int(r['memory']) for r in scalars if 'memory' in r)

    hourly = GPU_HOURLY_USD[params['gpu']]
    proj_4854_min = round((med_iter * 4854) / 60.0, 1)
    proj_9708_min = round((med_iter * 9708) / 60.0, 1)
    est_val_min = 6.0  # 6-mode VAL on A100/L40S
    report = {
        'run_id': params['run_id'],
        'mode': params['mode'],
        'branch': branch,
        'seed': seed,
        'max_iters': max_iters,
        'batch_size': batch_size,
        'gpu_requested': params['gpu'],
        'gpu_actual': gpu_name,
        'gpu_total_mb': gpu_total_mb,
        'start_ckpt_sha256': actual_sha,
        'tiles_dens': {'images': n_tiles, 'positives': n_pos},
        'train_seconds': train_s,
        'median_iter_time_s': round(med_iter, 4),
        'mean_iter_time_s': round(mean_iter, 4),
        'max_memory_mb': max_mem_mb,
        'vram_utilization_pct': round(100.0 * max_mem_mb / gpu_total_mb, 1),
        'first_loss': round(float(scalars[0]['loss']), 4),
        'last_loss': round(float(scalars[-1]['loss']), 4),
        'projected_4854_train_min': proj_4854_min,
        'projected_9708_train_min': proj_9708_min,
        'projected_4854_est_usd': round(((proj_4854_min + est_val_min) / 60.0) * hourly, 2),
        'projected_9708_est_usd': round(((proj_9708_min + est_val_min) / 60.0) * hourly, 2),
    }

    # 7. If mode == 'train', commit trained checkpoint to /vol IMMEDIATELY, then run 6-mode VAL eval
    if params['mode'] == 'train':
        ckpt = wd / f'iter_{max_iters}.pth'
        assert ckpt.is_file() and ckpt.stat().st_size > 10_000_000
        report['checkpoint_sha256'] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        report['results'] = {}
        report['infer_seconds'] = {}

        vol_dst = vol / 'runs' / params['run_id']
        if vol_dst.exists():
            shutil.rmtree(vol_dst)
        vol_dst.mkdir(parents=True)
        shutil.copyfile(ckpt, vol_dst / ckpt.name)
        for mp in sorted(wd.glob('milestone_iter_*.pth')):
            shutil.copyfile(mp, vol_dst / mp.name)
            report.setdefault('milestone_sha256', {})[mp.stem] = hashlib.sha256(mp.read_bytes()).hexdigest()
        shutil.copyfile(cfg_path, vol_dst / 'config.py')
        for sf in sorted(wd.rglob('scalars.json')):
            shutil.copyfile(sf, vol_dst / 'scalars.json')
        (vol_dst / 'train_checkpoint_ready.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        if commit_fn is not None:
            commit_fn()
        print(f'[Modal] Committed trained checkpoint to /vol/runs/{params["run_id"]} (sha={report["checkpoint_sha256"][:16]}...)', flush=True)

        infer_cfg = work / 'infer_cfg.py'
        subprocess.run([
            sys.executable, str(code / 'kaggle/make_config.py'),
            '--out', str(infer_cfg),
            '--train-ann', f'{ann_dir}/instances_train_fit.json',
            '--train-img', str(train_img_dir),
            '--val-ann', f'{ann_dir}/instances_val.json',
            '--val-img', str(val_img_dir),
            '--gpus', '1', '--workers', '0',
        ], env=env, check=True)

        infer_root = work / 'infer'
        for name, large_flag, soft_flag in [
            ('standard', '0', '0'),
            ('large', '1', '0'),
            ('large_soft', '1', '1'),
        ]:
            for imode in ('full', 'sliced'):
                rdir = infer_root / name / 'val'
                rdir.mkdir(parents=True, exist_ok=True)
                ienv = dict(env, TV1_LARGE=large_flag, TV1_SOFT=soft_flag)
                t_i0 = time.time()
                out_bbox = rdir / f'{imode}.bbox.json'
                out_met = rdir / f'{imode}.metrics.json'
                subprocess.run([
                    sys.executable, '-m', 'src.sliced_infer',
                    '--config', str(infer_cfg), '--checkpoint', str(ckpt),
                    '--ann', f'{ann_dir}/instances_val.json', '--img-dir', str(val_img_dir),
                    '--out', str(out_bbox), '--mode', imode,
                    '--shard', '0/1', '--grid', '2', '--overlap', '0.2',
                    '--edge-margin', '2.0', '--merge', 'nms',
                ], cwd=str(code), env=ienv, check=True)
                subprocess.run([
                    sys.executable, '-m', 'src.eval_maxdets',
                    '--ann', f'{ann_dir}/instances_val.json',
                    '--dets', str(out_bbox), '--k', '100,500', '--out', str(out_met),
                ], cwd=str(code), env=ienv, check=True)
                dt_i = round(time.time() - t_i0, 1)
                mdata = json.loads(out_met.read_text(encoding='utf-8'))
                assert all(0 < mdata[k][v] <= 100 for k in ('@100', '@500') for v in ('mAP', 'APs', 'AP50'))
                report['results'][f'{name}/{imode}'] = mdata
                report['infer_seconds'][f'{name}/{imode}'] = dt_i
                print(
                    f"[Modal VAL] {name:10s}/{imode:6s} ({dt_i:5.1f}s) | @100 mAP={mdata['@100']['mAP']:5.2f} APs={mdata['@100']['APs']:5.2f} "
                    f"| @500 mAP={mdata['@500']['mAP']:5.2f} APs={mdata['@500']['APs']:5.2f}",
                    flush=True,
                )

        # Persist full VAL predictions & final modal_report.json to Modal Volume /vol/runs/<run_id>
        if (vol_dst / 'infer').exists():
            shutil.rmtree(vol_dst / 'infer')
        shutil.copytree(infer_root, vol_dst / 'infer')
        report['wall_seconds'] = round(time.time() - t_wall0, 1)
        (vol_dst / 'modal_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        if commit_fn is not None:
            commit_fn()
    else:
        report['wall_seconds'] = round(time.time() - t_wall0, 1)
        bdir = vol / 'benchmarks'
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / f"{params['run_id']}.json").write_text(json.dumps(report, indent=2), encoding='utf-8')
        if commit_fn is not None:
            commit_fn()

    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['smoke', 'train'])
    ap.add_argument('--branch', required=True, choices=['hr', 'carafe', 'p2', 'carafe_p2'])
    ap.add_argument('--gpu', required=True, choices=['A100-40GB', 'A100-80GB', 'L40S'])
    ap.add_argument('--seed', type=int, default=2026, choices=[2026, 2027])
    ap.add_argument('--max-iters', type=int, default=0)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--run-id', default='')
    ap.add_argument('--detach', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    max_iters = a.max_iters or (100 if a.mode == 'smoke' else 9708)
    run_id = a.run_id or f'modal_{a.mode}_{a.branch}_{a.gpu.lower()}_i{max_iters}_s{a.seed}'
    payload = build_code_payload(a.branch, save_milestones=(a.mode == 'train' and max_iters == 9708))
    params = {
        'run_id': run_id,
        'mode': a.mode,
        'branch': a.branch,
        'gpu': a.gpu,
        'seed': a.seed,
        'max_iters': max_iters,
        'batch': a.batch,
        'workers': a.workers,
        'expected_start_sha': K09_S2026_SHA if a.seed == 2026 else A1_S2027_SHA,
        'expected_tiles': TILES_EXPECTED[a.seed],
        'payload': payload,
    }
    if a.dry_run:
        print(f'[DRY-RUN PASS] run_id={run_id} | branch={a.branch} | gpu={a.gpu} | iters={max_iters} | files={len(payload)}')
        return

    assert os.environ.get('MODAL_PROFILE') == 'anvi23052006', 'Set MODAL_PROFILE=anvi23052006'
    assert os.environ.get('RUN_MODAL_V3') == 'yes', 'Set RUN_MODAL_V3=yes to execute remote GPU job'

    import modal
    app = modal.App(run_id.replace('_', '-'))
    vol = modal.Volume.from_name('cs331-sage-v3')
    image = (
        modal.Image.debian_slim(python_version='3.11')
        .apt_install('libgl1', 'libglib2.0-0')
        .run_commands(
            'pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121',
            'pip install "numpy<2" "setuptools<70" "opencv-python<4.11" mmcv==2.1.0 --only-binary mmcv '
            '-f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html '
            'mmengine==0.10.4 mmdet==3.3.0 pycocotools ftfy regex',
            'python -c "from mmdet.apis import init_detector;from mmcv.ops import nms"',
        )
    )

    timeout_s = 1200 if a.mode == 'smoke' else 10800

    @app.function(
        image=image, gpu=a.gpu, volumes={'/vol': vol},
        timeout=timeout_s, retries=0, max_containers=1, scaledown_window=2, cpu=8, memory=32768,
        serialized=True,
    )
    def run_remote(p: dict) -> dict:
        res = _remote_worker(p, commit_fn=vol.commit)
        vol.commit()
        return res

    if a.detach:
        with modal.enable_output(), app.run(detach=True):
            fc = run_remote.spawn(params)
            meta_dir = ROOT / 'kaggle/build/modal'
            meta_dir.mkdir(parents=True, exist_ok=True)
            meta = {
                'run_id': run_id,
                'app_id': app.app_id,
                'call_id': fc.object_id,
                'branch': a.branch,
                'gpu': a.gpu,
                'max_iters': max_iters,
                'seed': a.seed,
                'batch': a.batch,
                'submitted_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                'volume_path': f'/runs/{run_id}',
            }
            mpath = meta_dir / f'{run_id}.json'
            mpath.write_text(json.dumps(meta, indent=2), encoding='utf-8')
            print(f'\n[MODAL DETACHED] app_id={app.app_id} | call_id={fc.object_id} | meta={mpath}', flush=True)
        return

    with modal.enable_output(), app.run():
        report = run_remote.remote(params)

    out_local = ROOT / 'docs/v3' / f'{run_id}.json'
    out_local.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\nSAVED LOCAL REPORT -> {out_local}', flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
