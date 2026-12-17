"""Build 2 private multi-cell Kaggle 2xT4 notebooks for CS331 V3 Stage 3 (Scenario S: 9,708 iters).

Consensus design (Antigravity + Codex gpt-6.3-astra, session 01a27e27):
  - E211 (`hr9708`):     trichh/cs331-v3-tv1-hr-dens-9708-2026     (stock FPN + stock GFLHead, 2000x1200)
  - E212 (`carafe9708`): trichh/cs331-v3-tv1-carafe-hr-9708-2026   (FPN_CARAFE_AMP + stock GFLHead, 2000x1200)

Scientific locks:
  1. Fresh optimizer & scheduler from exact K09 checkpoint (A1_1 iter_9708.pth, verified SHA-256),
     NOT resuming iter_4854.pth.
  2. Identical TILES_DENS (6,471 tiles, 193,220 positives, seed 2026), batch 4x2 T4, AMP, LR=0.005,
     LinearLR warmup 500, MultiStepLR milestones=[6472, 8899], gamma=0.1, DGQP OFF, EMA OFF.
  3. Primary headline checkpoint pre-registered as `iter_9708.pth` (6 VAL modes: standard/large/large_soft
     x full/sliced @100 & @500).
  4. Weight-only milestone checkpoints saved at 4854, 6472, 8899 via `MilestoneCheckpointHook` and
     audited on `large_soft/sliced` strictly as overfitting diagnostics (never cherry-picked as primary).
"""
import base64
import hashlib
import json
import zlib
from pathlib import Path
import nbformat as nb

root = Path(__file__).resolve().parents[2]
build = root / 'kaggle/build'
v3 = root / 'kaggle/v3'

K09_SHA = 'b865c8c86ac7baef76f0d7132c67ada7c1b7a4d257a79ca1e2af09ed7e145c8e'
MILESTONES = (4854, 6472, 8899)

BRANCHES = {
    'hr9708': dict(
        owner='trichh',
        slug='cs331-v3-tv1-hr-dens-9708-2026',
        dataset_sources=[
            'kushagrapandya/visdrone-dataset',
            'trichh/cs331-sage-data-v1',
            'trichh/cs331-sage-ckpts-v1',
        ],
        kernel_sources=[],
        extra_src=('milestone_ckpt.py',),
        title='E211 / G3-S1: HR-DENS 9,708 iters (stock FPN + stock GFLHead, fresh from K09)',
    ),
    'carafe9708': dict(
        owner='trichh',
        slug='cs331-v3-tv1-carafe-hr-9708-2026',
        dataset_sources=[
            'kushagrapandya/visdrone-dataset',
            'trichh/cs331-sage-data-v1',
            'trichh/cs331-sage-ckpts-v1',
        ],
        kernel_sources=[],
        extra_src=('gfl_v2_head.py', 'milestone_ckpt.py'),
        title='E212 / G3-S2: FPN_CARAFE_AMP 9,708 iters (CARAFE neck + stock GFLHead, fresh from K09)',
    ),
}


def patch_make_config(s: str, tag: str) -> str:
    assert s.count('scale=(1333, 800)') == 1
    s = s.replace('scale=(1333, 800)', 'scale=(2000, 1200)')
    if tag == 'hr9708':
        inject = (
            'lines.append("custom_imports = dict(imports=[\'src.milestone_ckpt\'], allow_failed_imports=False)")\n'
            'lines.append("custom_hooks = [dict(type=\'MilestoneCheckpointHook\', milestones=[4854, 6472, 8899])]")\n'
        )
    elif tag == 'carafe9708':
        inject = (
            'lines.append("custom_imports = dict(imports=[\'src.gfl_v2_head\', \'src.milestone_ckpt\'], allow_failed_imports=False)")\n'
            'lines.append("custom_hooks = [dict(type=\'MilestoneCheckpointHook\', milestones=[4854, 6472, 8899])]")\n'
            'lines.append("model[\'neck\'] = dict(_delete_=True, type=\'FPN_CARAFE_AMP\', in_channels=[256, 512, 1024, 2048], out_channels=256, start_level=1, num_outs=5, upsample_cfg=dict(type=\'carafe\', up_kernel=5, up_group=1, encoder_kernel=3, encoder_dilation=1, compressed_channels=64))")\n'
        )
    else:
        raise ValueError(tag)
    assert 'with open(a.out,' in s
    s = s.replace('with open(a.out,', inject + 'with open(a.out,', 1)
    compile(s, f'make_config_{tag}.py', 'exec')
    return s


def patch_sliced_infer(s: str) -> str:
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
    compile(s, 'sliced_infer_patched.py', 'exec')
    return s


def build_branch(tag: str):
    spec = BRANCHES[tag]
    slug = spec['slug']
    out = build / slug
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        'id': f"{spec['owner']}/{slug}",
        'title': slug,
        'code_file': f'{slug}.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_tpu': False,
        'enable_internet': True,
        'dataset_sources': spec['dataset_sources'],
        'competition_sources': [],
        'model_sources': [],
        'enable_gpu': True,
        'kernel_sources': spec['kernel_sources'],
        'machine_shape': 'NvidiaTeslaT4',
    }

    payload = {}
    for p in [*sorted((root / 'src').glob('*.py')), root / 'kaggle/runner.py', root / 'kaggle/make_config.py']:
        s = p.read_text(encoding='utf-8-sig')
        if p.name == 'make_config.py':
            s = patch_make_config(s, tag)
        elif p.name == 'sliced_infer.py':
            s = patch_sliced_infer(s)
        else:
            compile(s, str(p), 'exec')
        payload[p.relative_to(root).as_posix()] = base64.b64encode(zlib.compress(s.encode('utf-8'))).decode()

    for extra in spec['extra_src']:
        ep = v3 / extra
        es = ep.read_text(encoding='utf-8-sig')
        compile(es, str(ep), 'exec')
        payload[f'src/{extra}'] = base64.b64encode(zlib.compress(es.encode('utf-8'))).decode()

    book = nb.v4.new_notebook(
        metadata={
            'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
            'language_info': {'name': 'python'},
        }
    )

    def add(title: str, code: str):
        assert '__file__' not in code, f'__file__ forbidden in notebook cell: {title}'
        compile(code, title, 'exec')
        book.cells.extend([nb.v4.new_markdown_cell(f'## {title}'), nb.v4.new_code_cell(code)])

    add(
        f'1. Restore source payload & verify K09 checkpoint ({spec["title"]})',
        f"""import os, sys, subprocess, json, base64, zlib, hashlib
from pathlib import Path
os.chdir('/kaggle/working')
os.environ.update(MPLBACKEND='Agg', SAGE_STRICT_INPUTS='1', TV1_LARGE='0', TV1_SOFT='0')
for name, value in {payload!r}.items():
    p = Path('code') / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes(zlib.decompress(base64.b64decode(value)))
cands = [p for p in Path('/kaggle/input').rglob('iter_9708.pth') if 'A1_1' in str(p) and 's2027' not in str(p)]
assert len(cands) == 1, f'Expected 1 K09 checkpoint, found {{cands}}'
ck = cands[0]
sha = hashlib.sha256(ck.read_bytes()).hexdigest()
assert sha == {K09_SHA!r}, f'K09 SHA mismatch: {{sha}}'
Path('/tmp/k09_path.txt').write_text(str(ck))
print('Verified K09:', ck, sha)
def run(args):
    subprocess.run([sys.executable, 'code/kaggle/runner.py', *args.split()], check=True)
    return json.loads(Path('run_log.json').read_bytes())['stages']""",
    )

    smoke_check = {
        'hr9708': (
            "import sys\n"
            "sys.path.insert(0, '/kaggle/working/code')\n"
            "import torch, mmdet, src.milestone_ckpt\n"
            "from mmengine.config import Config\n"
            "from mmdet.registry import MODELS, HOOKS\n"
            "from mmdet.utils import register_all_modules\n"
            "from mmdet.structures import DetDataSample\n"
            "from mmengine.structures import InstanceData\n"
            "register_all_modules(init_default_scope=True)\n"
            "assert torch.cuda.device_count() == 2\n"
            "h = HOOKS.build(dict(type='MilestoneCheckpointHook', milestones=[4854, 6472, 8899]))\n"
            "assert h.milestones == {4854, 6472, 8899}\n"
            "cfg = Config.fromfile(str(mmdet.__path__[0]) + '/.mim/configs/gfl/gfl_r50_fpn_1x_coco.py')\n"
            "cfg.model.backbone.init_cfg = None\n"
            "cfg.model.bbox_head.num_classes = 10\n"
            "m = MODELS.build(cfg.model).cuda().train()\n"
            "assert type(m.neck).__name__ == 'FPN' and type(m.bbox_head).__name__ == 'GFLHead'\n"
            "ds = DetDataSample()\n"
            "ds.set_metainfo(dict(img_shape=(256,256), ori_shape=(256,256), pad_shape=(256,256), scale_factor=(1.0,1.0)))\n"
            "ds.gt_instances = InstanceData(bboxes=torch.tensor([[20.,20.,32.,32.],[100.,100.,140.,140.]], device='cuda'), labels=torch.tensor([0,3], device='cuda'))\n"
            "ds.ignored_instances = InstanceData(bboxes=torch.zeros((0,4), device='cuda'))\n"
            "with torch.cuda.amp.autocast(enabled=True):\n"
            "    losses = m.loss(torch.randn(2,3,256,256,device='cuda'), [ds, ds])\n"
            "tot = sum(sum(v) if isinstance(v,list) else v for v in losses.values())\n"
            "assert torch.isfinite(tot), losses\n"
            "tot.backward()\n"
            "print('HR-DENS 9708 CUDA AMP + MilestoneHook smoke OK:', float(tot))\n"
        ),
        'carafe9708': (
            "import sys\n"
            "sys.path.insert(0, '/kaggle/working/code')\n"
            "import torch, mmdet, src.gfl_v2_head, src.milestone_ckpt\n"
            "from mmengine.config import Config\n"
            "from mmdet.registry import MODELS, HOOKS\n"
            "from mmdet.utils import register_all_modules\n"
            "from mmdet.structures import DetDataSample\n"
            "from mmengine.structures import InstanceData\n"
            "register_all_modules(init_default_scope=True)\n"
            "assert torch.cuda.device_count() == 2\n"
            "h = HOOKS.build(dict(type='MilestoneCheckpointHook', milestones=[4854, 6472, 8899]))\n"
            "assert h.milestones == {4854, 6472, 8899}\n"
            "cfg = Config.fromfile(str(mmdet.__path__[0]) + '/.mim/configs/gfl/gfl_r50_fpn_1x_coco.py')\n"
            "cfg.model.backbone.init_cfg = None\n"
            "cfg.model.neck = dict(type='FPN_CARAFE_AMP', in_channels=[256,512,1024,2048], out_channels=256, start_level=1, num_outs=5, upsample_cfg=dict(type='carafe', up_kernel=5, up_group=1, encoder_kernel=3, encoder_dilation=1, compressed_channels=64))\n"
            "cfg.model.bbox_head.num_classes = 10\n"
            "m = MODELS.build(cfg.model).cuda().train()\n"
            "assert type(m.neck).__name__ == 'FPN_CARAFE_AMP' and type(m.bbox_head).__name__ == 'GFLHead'\n"
            "ds = DetDataSample()\n"
            "ds.set_metainfo(dict(img_shape=(256,256), ori_shape=(256,256), pad_shape=(256,256), scale_factor=(1.0,1.0)))\n"
            "ds.gt_instances = InstanceData(bboxes=torch.tensor([[20.,20.,32.,32.],[100.,100.,140.,140.]], device='cuda'), labels=torch.tensor([0,3], device='cuda'))\n"
            "ds.ignored_instances = InstanceData(bboxes=torch.zeros((0,4), device='cuda'))\n"
            "with torch.cuda.amp.autocast(enabled=True):\n"
            "    losses = m.loss(torch.randn(2,3,256,256,device='cuda'), [ds, ds])\n"
            "tot = sum(sum(v) if isinstance(v,list) else v for v in losses.values())\n"
            "assert torch.isfinite(tot), losses\n"
            "tot.backward()\n"
            "print('CARAFE-only 9708 CUDA AMP + MilestoneHook smoke OK:', float(tot))\n"
        ),
    }[tag]
    compile(smoke_check, f'smoke_{tag}', 'exec')

    add(
        '2. Install pinned MMDetection & CUDA AMP + MilestoneHook smoke test',
        f"""run('--stages env')
subprocess.run(['/tmp/mmvenv/bin/python', '-c', {smoke_check!r}], check=True)""",
    )

    add(
        '3. Reproduce K30 TILES_DENS (6,471 tiles, 193,220 positives)',
        """t = run('--stages tiles --train-split train_fit+train_monitor --tiles-name TILES_DENS --tiles-select density --tiles-cut-policy iscrowd --tiles-min-vis 0.5 --tiles-rho 0.25 --seed 2026')['tiles:TILES_DENS']
assert (t['images'], t['positives']) == (6471, 193220), t
print('TILES_DENS verified:', t)""",
    )

    add(
        f'4. Train {tag} (9,708 iters fresh from K09, batch 4x2 T4, LR 0.005, milestones 6472/8899, AMP, seed 2026)',
        """ck_path = Path('/tmp/k09_path.txt').read_text().strip()
run(f'--stages train --run-name DENS --train-split train_fit+train_monitor --synthetic A1_1,TILES_DENS --load-from {ck_path} --max-iters 9708 --batch 4 --workers 2 --seed 2026 --timeout-hours 9')
cfg_txt = Path('runs/DENS/config.py').read_text()
assert 'milestones=[6472, 8899]' in cfg_txt and 'max_iters=9708' in cfg_txt, cfg_txt
ckpt = Path('runs/DENS/work/iter_9708.pth')
assert ckpt.is_file() and ckpt.stat().st_size > 10_000_000
for ms in (4854, 6472, 8899):
    mp = Path(f'runs/DENS/work/milestone_iter_{ms}.pth')
    assert mp.is_file() and mp.stat().st_size > 10_000_000, f'Missing milestone ckpt {mp}'
    print('Milestone ckpt:', mp, mp.stat().st_size)
print('Primary trained checkpoint:', ckpt, ckpt.stat().st_size)""",
    )

    add(
        '5. Primary VAL eval (iter_9708): standard (1333x800, full & sliced hard NMS)',
        """os.environ.update(TV1_LARGE='0', TV1_SOFT='0')
run('--stages infer --models standard=runs/DENS/work/iter_9708.pth --infer-splits val --infer-modes full,sliced')""",
    )

    add(
        '6. Primary VAL eval (iter_9708): large (2000x1200, full & sliced hard NMS)',
        """os.environ.update(TV1_LARGE='1', TV1_SOFT='0')
run('--stages infer --models large=runs/DENS/work/iter_9708.pth --infer-splits val --infer-modes full,sliced')""",
    )

    add(
        '7. Primary VAL eval (iter_9708): large_soft (2000x1200, inner+outer Gaussian Soft-NMS sigma=0.5)',
        """os.environ.update(TV1_LARGE='1', TV1_SOFT='1')
run('--stages infer --models large_soft=runs/DENS/work/iter_9708.pth --infer-splits val --infer-modes full,sliced')""",
    )

    add(
        '8. Overfitting diagnostic VAL eval (milestone 4854/6472/8899 on large_soft/sliced ONLY)',
        """os.environ.update(TV1_LARGE='1', TV1_SOFT='1')
run('--stages infer --models m4854=runs/DENS/work/milestone_iter_4854.pth,m6472=runs/DENS/work/milestone_iter_6472.pth,m8899=runs/DENS/work/milestone_iter_8899.pth --infer-splits val --infer-modes sliced')""",
    )

    add(
        '9. Verify all evaluations, hashes, and write stage3_report.json',
        f"""report = {{
    'branch': {tag!r},
    'max_iters': 9708,
    'primary_checkpoint': 'runs/DENS/work/iter_9708.pth',
    'checkpoint_sha256': hashlib.sha256(Path('runs/DENS/work/iter_9708.pth').read_bytes()).hexdigest(),
    'milestone_sha256': {{}},
    'results': {{}},
    'milestone_diagnostics_large_soft_sliced': {{}},
}}
for n in ('standard', 'large', 'large_soft'):
    for m in ('full', 'sliced'):
        p = Path('infer') / n / 'val' / f'{{m}}.metrics.json'
        data = json.loads(p.read_bytes())
        assert all(0 < data[k][v] <= 100 for k in ('@100', '@500') for v in ('mAP', 'APs', 'AP50')), (n, m, data)
        report['results'][f'{{n}}/{{m}}'] = data
for ms in (4854, 6472, 8899):
    mp = Path(f'runs/DENS/work/milestone_iter_{{ms}}.pth')
    report['milestone_sha256'][str(ms)] = hashlib.sha256(mp.read_bytes()).hexdigest()
    p = Path('infer') / f'm{{ms}}' / 'val' / 'sliced.metrics.json'
    data = json.loads(p.read_bytes())
    assert all(0 < data[k][v] <= 100 for k in ('@100', '@500') for v in ('mAP', 'APs', 'AP50')), (ms, data)
    report['milestone_diagnostics_large_soft_sliced'][str(ms)] = data
Path('stage3_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2))""",
    )

    nb.validate(book)
    nb_path = out / meta['code_file']
    nb.write(book, nb_path)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    nb_sha = hashlib.sha256(nb_path.read_bytes()).hexdigest()
    print(f'[BUILT] {meta["id"]} | cells={len(book.cells)} | sha256={nb_sha} | path={nb_path}')


if __name__ == '__main__':
    for tag in ('hr9708', 'carafe9708'):
        build_branch(tag)
