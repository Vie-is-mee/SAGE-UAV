"""One entry point for SAGE-UAV. Explicit artefacts; fail fast; no new results by default."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ['--infer-splits','val','--infer-modes','full,sliced','--infer-model-nms','0.5',
            '--infer-score-thr','0.05','--infer-raw-max','3000','--infer-keep','3000','--infer-merge-nms','0.5']
# Named, deliberately separate research paths. Not all combinations were trained.
PROFILES = {
    'prepare': ['-m','kaggle.runner','--stages','prep,gen','--gen-sets','R1:random:static,A1_1:density:static,A1_3:scfrs:static'],
    'teacher': ['-m','kaggle.runner','--stages','env,train','--run-name','R0_fit','--train-split','train_fit','--max-iters','9708','--batch','4','--gpus','2','--seed','2026'],
    'predict-monitor': ['-m','kaggle.runner','--stages','predict','--predict-split','train_monitor'],
    'predict-flip': ['scripts/tv2_predict_flip.py'],
    'refine': ['scripts/materialize_b1_v2.py'],
    'mix': ['-m','src.sage_uav.tv2_cli','mix'],
    'tiles': ['-m','kaggle.runner','--stages','tiles'],
    'tv2prep': ['-m','kaggle.runner','--stages','tv2prep'],
    'audit': ['-m','src.sage_uav.tv2_coco'],
    'fixed-pool': ['scripts/build_fixed_pool.py'],
    'schedule': ['-m','src.sage_uav.interop'],
    'train': ['-m','kaggle.runner','--stages','train','--train-split','train_fit','--max-iters','9708','--batch','4','--gpus','2','--seed','2026'],
    'evaluate': ['-m','kaggle.runner','--stages','env,infer','--gpus','2'] + PROTOCOL,
    'collect': ['scripts/e030_collect.py'],
    'demo': ['demo/app.py'],
    'test': ['-m','pytest','-q'],
}
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def verify_assets(items):
    for item in items:
        p=Path(item['path'])
        expected=item['sha256'].lower()
        if not p.is_absolute() or len(expected)!=64 or sha256(p)!=expected:
            raise ValueError(f'asset SHA256 mismatch or invalid path: {p}')

def command(profile, args):
    if profile not in PROFILES: raise ValueError(f'unknown profile: {profile}')
    if profile == 'evaluate':
        if '--models' not in args: raise ValueError('evaluate requires --models NAME=/absolute/checkpoint.pth')
        spec=args[args.index('--models')+1]
        for pair in spec.split(','):
            name,path=pair.split('=',1)
            if not name or not Path(path).is_absolute():
                raise ValueError('evaluate requires explicit checkpoint paths')
        if any(x.startswith('--infer-') or x=='--stages' for x in args):
            raise ValueError('E030 protocol is locked; use legacy runner for other protocols')
    executable = '/tmp/mmvenv/bin/python' if profile in ('predict-flip','collect') else sys.executable
    return [executable, *PROFILES[profile], *args]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',required=True,help='JSON file with explicit input/work dirs, asset hashes and ordered steps')
    p.add_argument('--execute',action='store_true',help='Default only prints validated commands')
    a=p.parse_args()
    plan=json.loads(Path(a.plan).read_text(encoding='utf-8'))
    work=Path(plan['work_dir']); inp=Path(plan['input_dir'])
    if not work.is_absolute() or not inp.is_absolute(): raise ValueError('use absolute input/work paths')
    env=dict(os.environ,SAGE_WORK=str(work),SAGE_INPUT=str(inp),SAGE_STRICT_INPUTS='1',
             MPLBACKEND='Agg',PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'src')]))
    if plan.get('ann_dir'):
        ann=Path(plan['ann_dir'])
        if not ann.is_absolute(): raise ValueError('ann_dir must be absolute')
        env['SAGE_ANN_DIR']=str(ann)
    else: env.pop('SAGE_ANN_DIR',None)
    verify_assets(plan.get('assets',[]))
    if not plan['steps']: raise ValueError('plan must contain steps')
    # Build each step just before running, so later inputs can be created by earlier steps.
    for i,step in enumerate(plan['steps'],1):
        cmd=command(step['profile'],step.get('args',[]))
        print(json.dumps({'step':i,'profile':step['profile'],'argv':cmd},ensure_ascii=False),flush=True)
        if a.execute:
            subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    print('EXECUTED' if a.execute else 'PLAN ONLY — no training or inference executed')
if __name__=='__main__': main()
