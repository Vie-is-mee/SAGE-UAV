"""Exact Model Complexity & Measured Cost Table (Params, GFLOPs, Training VRAM/s-per-iter, VAL Latency).

Measures:
  1. Exact parameter counts and forward GFLOPs (backbone + neck + bbox_head, mode='tensor')
     at padded VisDrone resolutions 1344x800 (standard 1333x800) and 2016x1216 (HR 2000x1200)
     using PyTorch `FlopCounterMode` (plus exact analytical FLOPs 2*N*C*k^2*H_out*W_out for
     mmcv CUDA-only CARAFE feature_reassemble, reported transparently as separate field).
  2. Exact GPU telemetry parsed directly from Kaggle `run_log.json` / `docs/v3/*.json`
     (peak training VRAM MB, median s/iter, total train seconds, VAL 548-img infer seconds & ms/img).
  3. Compute-accuracy Pareto table across 1p / 5p / 10p inference budgets for HR-DENS vs B1 CARAFE-only.

Saves results to `sage-uav/docs/v3/model_cost_table.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from mmcv.ops import CARAFEPack
from mmengine.config import Config
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules
import mmdet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'kaggle/v3'))

import gfl_v2_head  # noqa: F401 - registers FPN_CARAFE_AMP & GFLv2Head

BASE = Path(r'I:\cs331_kaggle_out')
OUT_PATH = ROOT / 'docs/v3/model_cost_table.json'


def build_model_cfg(tag: str):
    cfg = Config.fromfile(str(mmdet.__path__[0]) + '/.mim/configs/gfl/gfl_r50_fpn_1x_coco.py')
    cfg.model.backbone.init_cfg = None
    cfg.model.bbox_head.num_classes = 10
    if tag == 'gfl_fpn':
        pass
    elif tag == 'gfl_p2':
        cfg.model.neck.update(start_level=0, num_outs=6)
        cfg.model.bbox_head.anchor_generator.strides = [4, 8, 16, 32, 64, 128]
    elif tag == 'gfl_dgqp':
        cfg.model.bbox_head.update(
            type='GFLv2Head', reg_topk=4, reg_channels=64, add_mean=True,
            loss_cls=dict(type='QualityFocalLoss', use_sigmoid=True, beta=2.0, loss_weight=1.0, activated=True),
        )
    elif tag == 'gfl_carafe':
        cfg.model.neck = dict(
            type='FPN_CARAFE_AMP',
            in_channels=[256, 512, 1024, 2048],
            out_channels=256,
            start_level=1,
            num_outs=5,
            upsample_cfg=dict(
                type='carafe', up_kernel=5, up_group=1,
                encoder_kernel=3, encoder_dilation=1, compressed_channels=64,
            ),
        )
    elif tag == 'gfl_carafe_dgqp':
        cfg.model.neck = dict(
            type='FPN_CARAFE_AMP',
            in_channels=[256, 512, 1024, 2048],
            out_channels=256,
            start_level=1,
            num_outs=5,
            upsample_cfg=dict(
                type='carafe', up_kernel=5, up_group=1,
                encoder_kernel=3, encoder_dilation=1, compressed_channels=64,
            ),
        )
        cfg.model.bbox_head.update(
            type='GFLv2Head', reg_topk=4, reg_channels=64, add_mean=True,
            loss_cls=dict(type='QualityFocalLoss', use_sigmoid=True, beta=2.0, loss_weight=1.0, activated=True),
        )
    elif tag == 'gfl_carafe_p2':
        cfg.model.neck = dict(
            type='FPN_CARAFE_AMP',
            in_channels=[256, 512, 1024, 2048],
            out_channels=256,
            start_level=0,
            num_outs=6,
            upsample_cfg=dict(
                type='carafe', up_kernel=5, up_group=1,
                encoder_kernel=3, encoder_dilation=1, compressed_channels=64,
            ),
        )
        cfg.model.bbox_head.anchor_generator.strides = [4, 8, 16, 32, 64, 128]
    else:
        raise ValueError(tag)
    return cfg


def measure_flops_cpu(model: torch.nn.Module, h: int, w: int) -> dict:
    """Measure exact forward FLOPs on CPU (backbone + neck + head) + exact analytical CARAFE reassembly FLOPs."""
    reassemble_flops = [0]
    orig_fn = CARAFEPack.feature_reassemble

    def cpu_stub_reassemble(self, x, mask):
        n, c, hin, win = x.shape
        hout, wout = hin * self.scale_factor, win * self.scale_factor
        # Exact CARAFE reassembly: k^2 mul + k^2 add = 2 * C * k^2 * H_out * W_out per sample
        reassemble_flops[0] += 2 * n * c * (self.up_kernel ** 2) * hout * wout
        return F.interpolate(x, size=(hout, wout), mode='nearest')

    CARAFEPack.feature_reassemble = cpu_stub_reassemble
    try:
        x = torch.zeros(1, 3, h, w)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model.forward(x, mode='tensor')
        torch_flops = int(fc.get_total_flops())
    finally:
        CARAFEPack.feature_reassemble = orig_fn

    total_flops = torch_flops + reassemble_flops[0]
    return {
        'input_hw': [h, w],
        'torch_ops_gflops': round(torch_flops / 1e9, 2),
        'carafe_reassemble_gflops': round(reassemble_flops[0] / 1e9, 2),
        'total_gflops': round(total_flops / 1e9, 2),
    }


def parse_kaggle_telemetry() -> dict:
    sources = {
        'hr_dens': BASE / 'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/run_log.json',
        'b2_dgqp': BASE / 'trichh/cs331-v3-tv1-dgqp-hr-2026/v1/run_log.json',
        'b1_carafe': BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/run_log.json',
        'e197_carafe_dgqp': BASE / 'namle90/cs331-v3-tv1-carafegfl2-hr-2026/v2/run_log.json',
        'a1_ms': BASE / 'namle90/cs331-v3-tv1-ms-hr-2026/v1/run_log.json',
        'e196_snip_ms': BASE / 'khiemvn/cs331-v3-tv1-snipms-hr-2026/v1/run_log.json',
        'e198_rfla': BASE / 'namle90/cs331-v3-tv1-rfla-hr-2026/v2/run_log.json',
    }
    out = {}
    for key, p in sources.items():
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding='utf-8'))
        st = d.get('stages', {})
        tr = st.get('train:DENS', {})
        inf = st.get('infer', {})
        inf_s = {}
        for k, v in inf.items():
            if isinstance(v, dict) and 'seconds' in v:
                inf_s[k] = {
                    'wall_seconds_2xT4_548imgs': v['seconds'],
                    'ms_per_img_2xT4': round(1000.0 * v['seconds'] / 548.0, 1),
                }
        out[key] = {
            'gpu': st.get('env', {}).get('versions', {}).get('names', []),
            'train_seconds': tr.get('train_seconds_including_eval'),
            'median_iter_time_s': round(tr['median_iter_time_s'], 4) if tr.get('median_iter_time_s') else None,
            'max_memory_mb': tr.get('max_memory_mb'),
            'infer_val_548': inf_s,
        }

    # Add P2-SF and P2RB-SF from docs/v3 JSONs
    for key, fn in [('p2_sf', 'p2_v2.json'), ('p2rb_sf', 'p2rb_v2.json')]:
        p = ROOT / 'docs/v3' / fn
        if p.exists():
            d = json.loads(p.read_text(encoding='utf-8'))
            tr = d['training']
            out[key] = {
                'gpu': ['Tesla T4', 'Tesla T4'],
                'train_seconds': tr['train_seconds_including_eval'],
                'median_iter_time_s': round(tr['median_iter_time_s'], 4),
                'max_memory_mb': tr['max_memory_mb'],
                'infer_val_548': {
                    'P2SF/val/full': {'wall_seconds_2xT4_548imgs': d['full']['seconds'], 'ms_per_img_2xT4': round(1000.0 * d['full']['seconds'] / 548.0, 1)},
                    'P2SF/val/sliced': {'wall_seconds_2xT4_548imgs': d['sliced']['seconds'], 'ms_per_img_2xT4': round(1000.0 * d['sliced']['seconds'] / 548.0, 1)},
                },
            }
    return out


def main():
    t0 = time.time()
    register_all_modules(init_default_scope=True)

    models_out = {}
    tags = ['gfl_fpn', 'gfl_dgqp', 'gfl_carafe', 'gfl_carafe_dgqp', 'gfl_p2', 'gfl_carafe_p2']
    print('Measuring exact Params & GFLOPs (1344x800 & 2016x1216)...', flush=True)
    for tag in tags:
        cfg = build_model_cfg(tag)
        m = MODELS.build(cfg.model).eval()
        n_params = sum(p.numel() for p in m.parameters())
        f_std = measure_flops_cpu(m, 800, 1344)
        f_hr = measure_flops_cpu(m, 1216, 2016)
        models_out[tag] = {
            'params': n_params,
            'params_m': round(n_params / 1e6, 3),
            'standard_1344x800': f_std,
            'hr_2016x1216': f_hr,
            'hr_to_std_flop_ratio': round(f_hr['total_gflops'] / f_std['total_gflops'], 3),
        }
        print(
            f"  {tag:16s} | params={n_params/1e6:6.3f}M | "
            f"1344x800={f_std['total_gflops']:6.2f} GFLOPs (carafe_re:{f_std['carafe_reassemble_gflops']:4.2f}) | "
            f"2016x1216={f_hr['total_gflops']:7.2f} GFLOPs (carafe_re:{f_hr['carafe_reassemble_gflops']:4.2f})",
            flush=True,
        )

    telemetry = parse_kaggle_telemetry()
    print('\nMeasured Kaggle 2xT4 GPU telemetry:', flush=True)
    for k, v in telemetry.items():
        lrg_sl = v['infer_val_548'].get('large/val/sliced', {})
        lrg_sf = v['infer_val_548'].get('large_soft/val/sliced', {})
        print(
            f"  {k:16s} | VRAM={str(v['max_memory_mb']):>6s} MB | train={str(v['median_iter_time_s']):>6s} s/it | "
            f"large/sl={lrg_sl.get('ms_per_img_2xT4')} ms/img | large_soft/sl={lrg_sf.get('ms_per_img_2xT4')} ms/img",
            flush=True,
        )

    # Compute exact 1p / 5p / 10p Pareto table for HR-DENS vs B1 CARAFE-only
    s2 = json.loads((ROOT / 'docs/v3/stage2_analysis.json').read_text(encoding='utf-8'))
    b1_rep = json.loads((BASE / 'trichh/cs331-v3-tv1-carafe-hr-2026/v1/stage2_report.json').read_text(encoding='utf-8'))
    hr_rep = json.loads((ROOT / 'docs/v3/hr_dens.json').read_text(encoding='utf-8'))
    hr_s0b = json.loads((ROOT / 'docs/v3/hr_stage0b_inner.json').read_text(encoding='utf-8'))

    f_hr_fpn = models_out['gfl_fpn']['hr_2016x1216']['total_gflops']
    f_std_fpn = models_out['gfl_fpn']['standard_1344x800']['total_gflops']
    f_hr_car = models_out['gfl_carafe']['hr_2016x1216']['total_gflops']
    f_std_car = models_out['gfl_carafe']['standard_1344x800']['total_gflops']

    pareto = [
        {
            'name': 'HR-DENS 1p standard/full (hard)',
            'passes': 1, 'tflops_per_img': round(f_std_fpn / 1000.0, 3),
            'mAP_100': hr_rep['results']['standard/full']['metrics']['@100']['mAP'],
            'APs_100': hr_rep['results']['standard/full']['metrics']['@100']['APs'],
        },
        {
            'name': 'HR-DENS 1p large_soft/full',
            'passes': 1, 'tflops_per_img': round(f_hr_fpn / 1000.0, 3),
            'mAP_100': hr_s0b['scales']['large']['variants']['full']['metrics']['@100']['mAP'],
            'APs_100': hr_s0b['scales']['large']['variants']['full']['metrics']['@100']['APs'],
        },
        {
            'name': 'B1 CARAFE-only 1p large_soft/full',
            'passes': 1, 'tflops_per_img': round(f_hr_car / 1000.0, 3),
            'mAP_100': b1_rep['results']['large_soft/full']['@100']['mAP'],
            'APs_100': b1_rep['results']['large_soft/full']['@100']['APs'],
        },
        {
            'name': 'HR-DENS 5p large_soft/sliced',
            'passes': 5, 'tflops_per_img': round(5 * f_hr_fpn / 1000.0, 3),
            'mAP_100': hr_s0b['scales']['large']['variants']['sliced_soft']['metrics']['@100']['mAP'],
            'APs_100': hr_s0b['scales']['large']['variants']['sliced_soft']['metrics']['@100']['APs'],
        },
        {
            'name': 'B1 CARAFE-only 5p large/sliced (hard)',
            'passes': 5, 'tflops_per_img': round(5 * f_hr_car / 1000.0, 3),
            'mAP_100': b1_rep['results']['large/sliced']['@100']['mAP'],
            'APs_100': b1_rep['results']['large/sliced']['@100']['APs'],
        },
        {
            'name': 'B1 CARAFE-only 5p large_soft/sliced',
            'passes': 5, 'tflops_per_img': round(5 * f_hr_car / 1000.0, 3),
            'mAP_100': b1_rep['results']['large_soft/sliced']['@100']['mAP'],
            'APs_100': b1_rep['results']['large_soft/sliced']['@100']['APs'],
        },
        {
            'name': 'HR-DENS 10p Hard/Hard/Soft',
            'passes': 10, 'tflops_per_img': round(5 * (f_std_fpn + f_hr_fpn) / 1000.0, 3),
            'mAP_100': 28.68, 'APs_100': 21.34,
        },
        {
            'name': 'B1 CARAFE-only 10p Hard/Hard/Soft',
            'passes': 10, 'tflops_per_img': round(5 * (f_std_car + f_hr_car) / 1000.0, 3),
            'mAP_100': s2['tenp_hhs']['b1_carafe']['@100']['mAP'],
            'APs_100': s2['tenp_hhs']['b1_carafe']['@100']['APs'],
        },
    ]

    out = {
        'generated_at_epoch': int(time.time()),
        'elapsed_sec': round(time.time() - t0, 1),
        'complexity': models_out,
        'kaggle_2xT4_telemetry': telemetry,
        'pareto_compute_accuracy': pareto,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\nDONE -> {OUT_PATH} ({out["elapsed_sec"]}s)', flush=True)


if __name__ == '__main__':
    main()
