"""Matched K30 trials with a second inference resolution on each checkpoint."""
from pathlib import Path
import nbformat as nb,base64,zlib,json,hashlib
root=Path(__file__).resolve().parents[2]
build=root/'kaggle/build'
def create(tag):
    slug='cs331-v3-tv1-'+tag+'-dens-2026'
    out=build/slug
    out.mkdir(exist_ok=True)
    meta=json.loads((build/'cs331-sage-k25-sf/kernel-metadata.json').read_bytes())
    meta.update(id='khiemvn/'+slug,title=slug,kernel_type='notebook',code_file=slug+'.ipynb')
    book=nb.v4.new_notebook(metadata={'kernelspec':dict(name='python3',language='python',display_name='Python 3')})
    payload={}
    for p in [*sorted((root/'src').glob('*.py')),root/'kaggle/runner.py',root/'kaggle/make_config.py']:
        s=p.read_text(encoding='utf-8-sig')
        if p.name=='make_config.py':
            if tag=='dcn':
                s=s.replace('with open(a.out,',"""lines.append("model['backbone']=dict(dcn=dict(type='DCNv2',deform_groups=1,fallback_on_stride=False),stage_with_dcn=(False,True,True,True))")
with open(a.out,""")
                assert 'stage_with_dcn' in s
            else:
                assert s.count('scale=(1333, 800)')==1
                s=s.replace('scale=(1333, 800)','scale=(2000, 1200)')
        if p.name=='sliced_infer.py':
            s=s.replace('    model = init_detector(','''    import os
    resize,=[x for x in cfg.test_dataloader.dataset.pipeline if x.type=="Resize"]
    assert tuple(resize.scale)==(1333,800)
    if os.environ.get("TV1_LARGE")=="1":
        resize.scale=(2000,1200)
    print("TV1 eval resize",resize.scale,flush=True)
    model = init_detector(''')
            assert 'TV1 eval resize' in s
        compile(s,str(p),'exec')
        payload[p.relative_to(root).as_posix()]=base64.b64encode(zlib.compress(s.encode())).decode()
    def add(title,s):
        assert '__file__' not in s
        compile(s,title,'exec')
        book.cells.extend([nb.v4.new_markdown_cell('## '+title),nb.v4.new_code_cell(s)])
    add('Restore source and verify K09',"""import os,sys,subprocess,json,base64,zlib,hashlib,shutil
from pathlib import Path
os.chdir('/kaggle/working')
os.environ.update(MPLBACKEND='Agg',SAGE_STRICT_INPUTS='1',TV1_LARGE='0')
for name,value in """+repr(payload)+""".items():
    p=Path('code')/name
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_bytes(zlib.decompress(base64.b64decode(value)))
ck,=Path('/kaggle/input').rglob('runs/A1_1/work/iter_9708.pth')
assert hashlib.sha256(ck.read_bytes()).hexdigest()=='b865c8c86ac7baef76f0d7132c67ada7c1b7a4d257a79ca1e2af09ed7e145c8e'
def run(args):
    subprocess.run([sys.executable,'code/kaggle/runner.py',*args.split()],check=True)
    return json.loads(Path('run_log.json').read_bytes())['stages']""")
    add('Install pinned MMDetection',"""run('--stages env')
subprocess.run(['/tmp/mmvenv/bin/python','-c','import torch; assert torch.cuda.device_count()==2'],check=True)""")
    add('Reproduce K30 density tiles',"""t=run('--stages tiles --train-split train_fit+train_monitor --tiles-name TILES_DENS --tiles-select density --tiles-cut-policy iscrowd --tiles-min-vis 0.5 --tiles-rho 0.25 --seed 2026')['tiles:TILES_DENS']
assert (t['images'],t['positives'])==(6471,193220),t""")
    add('Fine-tune '+tag,"""run('--stages train --run-name DENS --train-split train_fit+train_monitor --synthetic A1_1,TILES_DENS --load-from auto --ckpt-glob runs/A1_1/work/iter_9708.pth --max-iters 4854 --batch 4 --workers 2 --seed 2026 --timeout-hours 6')
assert Path('runs/DENS/work/iter_4854.pth').stat().st_size>10000000""")
    for n,flag in [('standard','0'),('large','1')]:
        add('VAL '+n,f"""os.environ['TV1_LARGE']='{flag}'
run('--stages infer --models {n}=runs/DENS/work/iter_4854.pth --infer-splits val --infer-modes full,sliced')""")
    add('Verify four evaluations',"""report={}
for n in ('standard','large'):
    for m in ('full','sliced'):
        p=Path('infer')/n/'val'/f'{m}.metrics.json'
        data=json.loads(p.read_bytes())
        assert all(0<data[k][v]<=100 for k in ('@100','@500') for v in ('mAP','APs','AP50'))
        report[n+'/'+m]=data
Path('dens_report.json').write_text(json.dumps(report,allow_nan=False))
print(report)""")
    nb.validate(book)
    nb.write(book,out/meta['code_file'])
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    print(slug,len(book.cells))
if __name__=='__main__':
    for tag in ('dcn','hr'):create(tag)
