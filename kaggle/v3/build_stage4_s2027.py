"""Build 2 private multi-cell Kaggle 2xT4 notebooks for CS331 V3 Stage 4 (Seed 2027 Reproducibility).

Strictly dry-run / local-only builder (no remote side effects). Locked until Stage 3 (E211-E212)
determines the winning training budget (--max-iters 4854 or 9708).

Scientific locks:
  1. Starting checkpoint: exact `A1_1_s2027/work/iter_9708.pth` (verified SHA-256 `3a8c06bc...`).
  2. TILES_DENS generated with `--seed 2027`, hard-asserting exact `(6471, 193263)` verified locally
     against `src/tiles.py`.
  3. Fresh optimizer & scheduler, `batch 4x2 T4`, `lr=0.005`, AMP, `--seed 2027`, `DGQP OFF`, NO EMA.
  4. Evaluates VAL ONLY (6 modes: standard/large/large_soft x full/sliced, @100 & @500).
     `test-dev` remains strictly LOCKED until 2-seed VAL + paired/cluster bootstrap conclude.
"""
import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path
import nbformat as nb

root = Path(__file__).resolve().parents[2]
build = root / 'kaggle/build'
v3 = root / 'kaggle/v3'

A1_S2027_SHA = '3a8c06bcd2fb0a7861bdb9534d172c6c17c26d8529c90e26a566aa1f2257e30c'
TILES_S2027_EXPECTED = (6471, 193263)


def patch_make_config(s: str, branch: str) -> str:
    assert s.count('scale=(1333, 800)') == 1
    s = s.replace('scale=(1333, 800)', 'scale=(2000, 1200)')
    if branch == 'hr':
        pass
    elif branch == 'carafe':
        inject = (
            'lines.append("custom_imports = dict(imports=[\'src.gfl_v2_head\'], allow_failed_imports=False)")\n'
            'lines.append("model[\'neck\'] = dict(_delete_=True, type=\'FPN_CARAFE_AMP\', in_channels=[256, 512, 1024, 2048], out_channels=256, start_level=1, num_outs=5, upsample_cfg=dict(type=\'carafe\', up_kernel=5, up_group=1, encoder_kernel=3, encoder_dilation=1, compressed_channels=64))")\n'
        )
        assert 'with open(a.out,' in s
        s = s.replace('with open(a.out,', inject + 'with open(a.out,', 1)
    else:
        raise ValueError(branch)
    compile(s, f'make_config_s2027_{branch}.py', 'exec')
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


def build_branch(branch: str, owner: str, max_iters: int):
    assert branch in ('hr', 'carafe')
    assert max_iters in (4854, 9708)
    assert owner in ('trichh', 'namle90', 'khiemvn')
    suffix = '' if max_iters == 4854 else f'-{max_iters}'
    slug = (
        f'cs331-v3-tv1-hr-dens{suffix}-2027'
        if branch == 'hr'
        else f'cs331-v3-tv1-carafe-hr{suffix}-2027'
    )
    timeout_h = 6 if max_iters == 4854 else 9
    m1, m2 = round(max_iters * 8 / 12), round(max_iters * 11 / 12)
    extra_src = ('gfl_v2_head.py',) if branch == 'carafe' else ()
    title = (
        f'G4-1: HR-DENS seed 2027 ({max_iters} iters, stock FPN + GFLHead)'
        if branch == 'hr'
        else f'G4-2: FPN_CARAFE_AMP seed 2027 ({max_iters} iters, CARAFE neck + GFLHead)'
    )

    out = build / slug
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        'id': f'{owner}/{slug}',
        'title': slug,
        'code_file': f'{slug}.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_tpu': False,
        'enable_internet': True,
        'dataset_sources': [
            'kushagrapandya/visdrone-dataset',
            f'{owner}/cs331-sage-data-v1',
            f'{owner}/cs331-sage-ckpts-v1',
        ],
        'competition_sources': [],
        'model_sources': [],
        'enable_gpu': True,
        'kernel_sources': [],
        'machine_shape': 'NvidiaTeslaT4',
    }

    payload = {}
    for p in [*sorted((root / 'src').glob('*.py')), root / 'kaggle/runner.py', root / 'kaggle/make_config.py']:
        s = p.read_text(encoding='utf-8-sig')
        if p.name == 'make_config.py':
            s = patch_make_config(s, branch)
        elif p.name == 'sliced_infer.py':
            s = patch_sliced_infer(s)
        else:
            compile(s, str(p), 'exec')
        payload[p.relative_to(root).as_posix()] = base64.b64encode(zlib.compress(s.encode('utf-8'))).decode()

    for extra in extra_src:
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

    def add(heading: str, code: str):
        assert '__file__' not in code, f'__file__ forbidden: {heading}'
        compile(code, heading, 'exec')
        book.cells.extend([nb.v4.new_markdown_cell(f'## {heading}'), nb.v4.new_code_cell(code)])

    add(
        f'1. Restore payload & verify A1_1_s2027 checkpoint ({title})',
        f"""import os, sys, subprocess, json, base64, zlib, hashlib
from pathlib import Path
os.chdir('/kaggle/working')
os.environ.update(MPLBACKEND='Agg', SAGE_STRICT_INPUTS='1', TV1_LARGE='0', TV1_SOFT='0')
for name, value in {payload!r}.items():
    p = Path('code') / name
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_bytes(zlib.decompress(base64.b64decode(value)))
cands = [p for p in Path('/kaggle/input').rglob('iter_9708.pth') if 'A1_1_s2027' in str(p)]
assert len(cands) == 1, f'Expected 1 A1_1_s2027 checkpoint, found {{cands}}'
ck = cands[0]
sha = hashlib.sha256(ck.read_bytes()).hexdigest()
assert sha == {A1_S2027_SHA!r}, f'A1_1_s2027 SHA mismatch: {{sha}}'
Path('/tmp/s2027_path.txt').write_text(str(ck))
print('Verified A1_1_s2027:', ck, sha)
def run(args):
    subprocess.run([sys.executable, 'code/kaggle/runner.py', *args.split()], check=True)
    return json.loads(Path('run_log.json').read_bytes())['stages']""",
    )

    smoke_check = (
        "import sys\n"
        "sys.path.insert(0, '/kaggle/working/code')\n"
        + ("import torch, mmdet, src.gfl_v2_head\n" if branch == 'carafe' else "import torch, mmdet\n")
        + "from mmengine.config import Config\n"
        "from mmdet.registry import MODELS\n"
        "from mmdet.utils import register_all_modules\n"
        "from mmdet.structures import DetDataSample\n"
        "from mmengine.structures import InstanceData\n"
        "register_all_modules(init_default_scope=True)\n"
        "assert torch.cuda.device_count() == 2\n"
        "cfg = Config.fromfile(str(mmdet.__path__[0]) + '/.mim/configs/gfl/gfl_r50_fpn_1x_coco.py')\n"
        "cfg.model.backbone.init_cfg = None\n"
        + (
            "cfg.model.neck = dict(type='FPN_CARAFE_AMP', in_channels=[256,512,1024,2048], out_channels=256, start_level=1, num_outs=5, upsample_cfg=dict(type='carafe', up_kernel=5, up_group=1, encoder_kernel=3, encoder_dilation=1, compressed_channels=64))\n"
            if branch == 'carafe' else ""
        )
        + "cfg.model.bbox_head.num_classes = 10\n"
        "m = MODELS.build(cfg.model).cuda().train()\n"
        + f"assert type(m.neck).__name__ == {'FPN_CARAFE_AMP' if branch == 'carafe' else 'FPN'!r} and type(m.bbox_head).__name__ == 'GFLHead'\n"
        "ds = DetDataSample()\n"
        "ds.set_metainfo(dict(img_shape=(256,256), ori_shape=(256,256), pad_shape=(256,256), scale_factor=(1.0,1.0)))\n"
        "ds.gt_instances = InstanceData(bboxes=torch.tensor([[20.,20.,32.,32.],[100.,100.,140.,140.]], device='cuda'), labels=torch.tensor([0,3], device='cuda'))\n"
        "ds.ignored_instances = InstanceData(bboxes=torch.zeros((0,4), device='cuda'))\n"
        "with torch.cuda.amp.autocast(enabled=True):\n"
        "    losses = m.loss(torch.randn(2,3,256,256,device='cuda'), [ds, ds])\n"
        "tot = sum(sum(v) if isinstance(v,list) else v for v in losses.values())\n"
        "assert torch.isfinite(tot), losses\n"
        "tot.backward()\n"
        f"print('Stage4 s2027 {branch} CUDA AMP smoke OK:', float(tot))\n"
    )
    compile(smoke_check, f'smoke_s2027_{branch}', 'exec')

    add(
        '2. Install pinned MMDetection & CUDA AMP smoke test',
        f"""run('--stages env')
subprocess.run(['/tmp/mmvenv/bin/python', '-c', {smoke_check!r}], check=True)""",
    )

    add(
        '3. Reproduce TILES_DENS seed 2027 (6,471 tiles, 193,263 positives)',
        f"""t = run('--stages tiles --train-split train_fit+train_monitor --tiles-name TILES_DENS --tiles-select density --tiles-cut-policy iscrowd --tiles-min-vis 0.5 --tiles-rho 0.25 --seed 2027')['tiles:TILES_DENS']
assert (t['images'], t['positives']) == {TILES_S2027_EXPECTED!r}, t
print('TILES_DENS s2027 verified:', t)""",
    )

    add(
        f'4. Train {branch} seed 2027 ({max_iters} iters fresh from A1_1_s2027, batch 4x2 T4, LR 0.005, AMP)',
        f"""ck_path = Path('/tmp/s2027_path.txt').read_text().strip()
run(f'--stages train --run-name DENS --train-split train_fit+train_monitor --synthetic A1_1,TILES_DENS --load-from {{ck_path}} --max-iters {max_iters} --batch 4 --workers 2 --seed 2027 --timeout-hours {timeout_h}')
cfg_txt = Path('runs/DENS/config.py').read_text()
assert 'milestones=[{m1}, {m2}]' in cfg_txt and 'max_iters={max_iters}' in cfg_txt and 'seed=2027' in cfg_txt, cfg_txt
ckpt = Path('runs/DENS/work/iter_{max_iters}.pth')
assert ckpt.is_file() and ckpt.stat().st_size > 10_000_000
print('Trained s2027 checkpoint:', ckpt, ckpt.stat().st_size)""",
    )

    add(
        '5. VAL eval: standard (1333x800, full & sliced hard NMS)',
        f"""os.environ.update(TV1_LARGE='0', TV1_SOFT='0')
run('--stages infer --models standard=runs/DENS/work/iter_{max_iters}.pth --infer-splits val --infer-modes full,sliced')""",
    )

    add(
        '6. VAL eval: large (2000x1200, full & sliced hard NMS)',
        f"""os.environ.update(TV1_LARGE='1', TV1_SOFT='0')
run('--stages infer --models large=runs/DENS/work/iter_{max_iters}.pth --infer-splits val --infer-modes full,sliced')""",
    )

    add(
        '7. VAL eval: large_soft (2000x1200, inner+outer Gaussian Soft-NMS sigma=0.5)',
        f"""os.environ.update(TV1_LARGE='1', TV1_SOFT='1')
run('--stages infer --models large_soft=runs/DENS/work/iter_{max_iters}.pth --infer-splits val --infer-modes full,sliced')""",
    )

    add(
        '8. Verify all 6 VAL evaluations and write stage4_s2027_report.json',
        f"""ckpt = Path('runs/DENS/work/iter_{max_iters}.pth')
report = {{
    'branch': {branch!r},
    'seed': 2027,
    'max_iters': {max_iters},
    'start_ckpt_sha256': {A1_S2027_SHA!r},
    'checkpoint_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(),
    'results': {{}},
}}
for n in ('standard', 'large', 'large_soft'):
    for m in ('full', 'sliced'):
        p = Path('infer') / n / 'val' / f'{{m}}.metrics.json'
        data = json.loads(p.read_bytes())
        assert all(0 < data[k][v] <= 100 for k in ('@100', '@500') for v in ('mAP', 'APs', 'AP50')), (n, m, data)
        report['results'][f'{{n}}/{{m}}'] = data
Path('stage4_s2027_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
print(json.dumps(report, indent=2))""",
    )

    nb.validate(book)
    nb_path = out / meta['code_file']
    nb.write(book, nb_path)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    nb_sha = hashlib.sha256(nb_path.read_bytes()).hexdigest()
    print(f'[BUILT DRY-RUN] {meta["id"]} | iters={max_iters} | cells={len(book.cells)} | sha256={nb_sha[:16]}... | path={nb_path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--owner', default='trichh', choices=['trichh', 'namle90', 'khiemvn'])
    ap.add_argument('--max-iters', type=int, default=9708, choices=[4854, 9708])
    ap.add_argument('--branches', default='hr,carafe')
    a = ap.parse_args()
    for b in a.branches.split(','):
        build_branch(b.strip(), a.owner, a.max_iters)


if __name__ == '__main__':
    main()
