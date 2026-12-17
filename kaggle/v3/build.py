"""Prepare a private multi-cell V3 notebook, no remote side effects."""
import sys,json,nbformat as nb,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
rb='--rb' in sys.argv
slug='cs331-v3-tv1-'+('p2rb' if rb else 'p2')+'-sf-2026'
out=root/'kaggle/build'/slug
out.mkdir(exist_ok=True)
meta=json.loads((out.parent/'cs331-sage-k25-sf/kernel-metadata.json').read_bytes())
meta.update(id='khiemvn/'+slug,title=slug,kernel_type='notebook',code_file=slug+'.ipynb')
book=nb.v4.new_notebook(metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python'),'language_info':dict(name='python')})
def step(title,code):
    assert '__file__' not in code and book.metadata.kernelspec.name=='python3'
    compile(code,title,'exec')
    book.cells.extend([nb.v4.new_markdown_cell('## '+title),nb.v4.new_code_cell(code)])
files=[*sorted((root/'src').glob('*.py')),root/'kaggle/runner.py',root/'kaggle/make_config.py',root/'kaggle/v3/warm.py']
import base64,zlib
payload={p.relative_to(root).as_posix():base64.b64encode(zlib.compress(p.read_bytes())).decode() for p in files}
if rb:
    cfg=(root/'kaggle/make_config.py').read_text(encoding='utf8')
    addition="""if a.neck == 'p2':
    lines += ["custom_imports = dict(imports=['src.level_balance'], allow_failed_imports=False)",
              "model['bbox_head']['type']='LevelBalancedGFLHead'"]

"""
    cfg=cfg.replace('with open(a.out,',addition+'with open(a.out,')
    assert addition in cfg
    compile(cfg,'config','exec')
    for key,data in [('kaggle/make_config.py',cfg.encode()),('src/level_balance.py',(root/'kaggle/v3/level_balance.py').read_bytes())]:
        compile(data,key,'exec')
        payload[key]=base64.b64encode(zlib.compress(data)).decode()
for p in files:compile(p.read_bytes(),str(p),'exec')
step('1. Restore pinned project modules',"""import os,sys,subprocess,json,math,base64,zlib,shutil
from pathlib import Path
os.chdir('/kaggle/working')
os.environ.update(MPLBACKEND='Agg',SAGE_STRICT_INPUTS='1')
def run(tag,args):
    subprocess.run([sys.executable,'code/kaggle/runner.py',*args.split()],check=True)
    shutil.copyfile('run_log.json',tag+'.json')
    return json.loads(Path(tag+'.json').read_bytes())['stages']
for name,data in """+repr(payload)+""".items():
    p=Path('code')/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(zlib.decompress(base64.b64decode(data)))""")
step('2. MMDetection and device check',"""run('environment','--stages env')""")
step('3. Transfer K09 weights by stride',"""subprocess.run(['/tmp/mmvenv/bin/python','code/kaggle/v3/warm.py'],check=True)""")
step('4. Reproduce seed 2026 tile set',"""tiles=run('tiles','--stages tiles --train-split train_fit+train_monitor --seed 2026')
t=tiles['tiles:TILES']
assert (t['images'],t['positives'])==(6198,116917),t""")
step('5. Train dense P2 through P7',"""train=run('training','--stages train --neck p2 --run-name P2SF --synthetic A1_1,TILES --train-split train_fit+train_monitor --load-from /tmp/p2.pth --max-iters 4854 --batch 4 --workers 2 --seed 2026 --timeout-hours 7')
assert Path('runs/P2SF/work/iter_4854.pth').stat().st_size>10000000""")
step('6. VAL only, full and K25 slicing',"""result=run('validation','--stages infer --neck p2 --models P2SF=runs/P2SF/work/iter_4854.pth --infer-modes full,sliced --infer-splits val')""")
step('7. Check both outputs and configuration',"""report={}
for mode in ('full','sliced'):
    folder=Path('infer/P2SF/val')
    assert 'num_outs=6' in (folder/'config.py').read_text()
    m=json.loads((folder/(mode+'.metrics.json')).read_bytes())
    assert all(0<m[k][metric]<=100 for k in ('@100','@500') for metric in ('APs','mAP','AP50'))
    report[mode]=m
Path('v3_report.json').write_text(json.dumps(report,allow_nan=False))
print(report)""")
if rb:
    book.cells[8].source+=' with QueryDet per-level loss weights'
    book.cells[-1].source="assert 'LevelBalancedGFLHead' in Path('runs/P2SF/config.py').read_text()\n"+book.cells[-1].source
for cell in book.cells:
    if cell.cell_type=='code':compile(cell.source,'final','exec')
nb.validate(book)
nb.write(book,out/meta['code_file'])
(out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
print(len(book.cells),hashlib.sha256((out/meta['code_file']).read_bytes()).hexdigest())
