"""Offline test: generated GFL config really selects the B2 registered sampler."""
import ast
import os
from pathlib import Path
import subprocess
import sys


def test_generated_mmconfig_contains_b2_sampler(tmp_path):
    fake=tmp_path/'mmdet'
    base=fake/'.mim/configs/gfl'
    base.mkdir(parents=True)
    (fake/'__init__.py').write_text("__version__='3.3.0'\n")
    (base/'gfl_r50_fpn_1x_coco.py').write_text("model = dict()\n")
    cfg=tmp_path/'cfg.py'
    env=dict(os.environ,PYTHONPATH=str(tmp_path)+os.pathsep+os.environ.get('PYTHONPATH',''))
    cmd=[sys.executable,'kaggle/make_config.py',
         '--out',str(cfg),'--train-ann','fit.json,syn.json',
         '--train-img','fit_images,syn_images','--val-ann','val.json',
         '--val-img','val_images','--max-iters','6',
         '--batch','2','--gpus','2','--tv2-schedule','schedule.json']
    out=subprocess.run(cmd,env=env,text=True,capture_output=True)
    assert out.returncode == 0, out.stdout+out.stderr
    result=cfg.read_text()
    ast.parse(result)
    assert "type='TV2ScheduleSampler'" in result
    assert "src.sage_uav.tv2_mmengine" in result
    assert "batch_sampler=None" in result
    assert "type='IterBasedTrainLoop'" in result


def test_b2_rejects_epoch_training_config(tmp_path):
    fake=tmp_path/'mmdet'
    base=fake/'.mim/configs/gfl'
    base.mkdir(parents=True)
    (fake/'__init__.py').write_text("")
    (base/'gfl_r50_fpn_1x_coco.py').write_text("model = dict()\n")
    env=dict(os.environ,PYTHONPATH=str(tmp_path)+os.pathsep+os.environ.get('PYTHONPATH',''))
    cmd=[sys.executable,'kaggle/make_config.py',
         '--out',str(tmp_path/'bad.py'),'--train-ann','fit.json,syn.json',
         '--train-img','fit_images,syn_images','--val-ann','val.json',
         '--val-img','val_images','--tv2-schedule','schedule.json']
    out=subprocess.run(cmd,env=env,text=True,capture_output=True)
    assert out.returncode != 0
    assert 'requires --max-iters' in out.stderr


def test_kaggle_runner_compiles():
    ast.parse(Path('kaggle/runner.py').read_text(encoding='utf-8'))


def test_b2_combined_with_nwd_imports_both_modules(tmp_path):
    fake=tmp_path/'mmdet'
    base=fake/'.mim/configs/gfl'
    base.mkdir(parents=True)
    (fake/'__init__.py').write_text("")
    (base/'gfl_r50_fpn_1x_coco.py').write_text("model = dict()\n")
    cfg=tmp_path/'combo.py'
    env=dict(os.environ,PYTHONPATH=str(tmp_path)+os.pathsep+os.environ.get('PYTHONPATH',''))
    args=[sys.executable,'kaggle/make_config.py',
          '--out',str(cfg),'--train-ann','fit.json,syn.json',
          '--train-img','fit_images,syn_images','--val-ann','val.json',
          '--val-img','val_images','--max-iters','6','--batch','2','--gpus','2',
          '--tv2-schedule','schedule.json','--assigner-iou','nwd']
    res=subprocess.run(args,env=env,text=True,capture_output=True)
    assert res.returncode==0, res.stderr
    content=cfg.read_text()
    assert "src.nwd_overlaps" in content and "src.sage_uav.tv2_mmengine" in content
    assert content.rfind("custom_imports = ") > content.find("NWDOverlaps2D")
    ast.parse(content)
