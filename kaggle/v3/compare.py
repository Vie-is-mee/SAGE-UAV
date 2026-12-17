"""Compare a verified V3 event to local K25. Read downloaded metrics as data only."""
import sys,json,math,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
base=Path('I:/cs331_kaggle_out')
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
def compare(tag,version):
    assert tag in ('p2','p2rb') and version>=2
    ref=f'khiemvn/cs331-v3-tv1-{tag}-sf-2026'
    event=read(root/'kaggle/build/watch'/ref/f'v{version}.json')
    out=base/ref/f'v{version}'
    assert event==dict(kernel=ref,version=version,status='COMPLETE',output=str(out))
    stages=read(out/'validation.json')['stages']
    for key in ('env','tiles','train:P2SF','infer'):assert stages[key]['status']=='done'
    tiles=stages['tiles:TILES']
    assert (tiles['images'],tiles['positives'])==(6198,116917)
    assert 'num_classes=10' in (out/'runs/P2SF/config.py').read_text()
    assert ('LevelBalancedGFLHead' in (out/'runs/P2SF/config.py').read_text())==(tag=='p2rb')
    model=out/'runs/P2SF/work/iter_4854.pth'
    assert model.stat().st_size>10000000
    metrics=read(out/'v3_report.json')
    row=dict(event=event,checkpoint=sha(model),warm=read(out/'warm.json'),training=read(out/'runs/P2SF/metrics.json'))
    assert row['training']['val_metrics']
    for mode in ('full','sliced'):
        p=out/'infer/P2SF/val'
        pred=p/f'{mode}.bbox.json'
        boxes=read(pred)
        assert boxes and all(1<=x['category_id']<=10 and 0<=x['score']<=1 for x in boxes)
        assert metrics[mode]==read(p/f'{mode}.metrics.json')==stages['infer'][f'P2SF/val/{mode}']['metrics']
        refm=read(base/f'k25/infer/SF_T/val/{mode}.metrics.json')
        row[mode]=dict(n=len(boxes),images=len({x['image_id'] for x in boxes}),sha=sha(pred),seconds=stages['infer'][f'P2SF/val/{mode}']['seconds'],metrics=metrics[mode])
        for k in ('@100','@500'):
            row[mode]['delta'+k]={x:round(metrics[mode][k][x]-refm[k][x],3) for x in ['mAP','APs','AP50','AP75','APm','APl']}
        print(mode,row[mode]['delta@100'])
    (root/f'docs/v3/{tag}_v{version}.json').write_text(json.dumps(row,indent=2,allow_nan=False))
if __name__=='__main__':compare(sys.argv[1],int(sys.argv[2]))
