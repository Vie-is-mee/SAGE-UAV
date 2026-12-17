"""Verify DENS trials without loading any remote Python or pickled model."""
import hashlib,json,sys,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
base=Path('I:/cs331_kaggle_out')
def read(p):return json.loads(p.read_bytes())
def verify(tag):
    assert tag in ('dcn','hr')
    ref=f'khiemvn/cs331-v3-tv1-{tag}-dens-2026'
    e=read(root/'kaggle/build/watch'/ref/'v1.json')
    out=base/ref/'v1'
    assert e==dict(kernel=ref,version=1,status='COMPLETE',output=str(out))
    s=read(out/'run_log.json')['stages']
    assert all(s[k]['status']=='done' for k in ['env','tiles','train:DENS','infer'])
    t=s['tiles:TILES_DENS']
    assert (t['images'],t['positives'])==(6471,193220)
    cfg=(out/'runs/DENS/config.py').read_text()
    assert 'num_classes=10' in cfg and ('stage_with_dcn' in cfg)==(tag=='dcn') and ('scale=(2000, 1200)' in cfg)==(tag=='hr')
    ck=out/'runs/DENS/work/iter_4854.pth'
    assert ck.stat().st_size>10000000 and zipfile.ZipFile(ck).testzip() is None
    data=read(out/'dens_report.json')
    ids={i['id'] for i in read(base/'k01/data/annotations/instances_val.json')['images']}
    assert len(ids)==548
    result=dict(event=e,weights=hashlib.sha256(ck.read_bytes()).hexdigest(),training=read(out/'runs/DENS/metrics.json'),results={})
    for n in ('standard','large'):
        for mode in ('full','sliced'):
            p=out/'infer'/n/'val'
            key=n+'/'+mode
            log=s['infer'][n+'/val/'+mode]
            m=data[key]
            assert m==log['metrics']==read(p/(mode+'.metrics.json'))
            pred=read(p/(mode+'.bbox.json'))
            assert {x['image_id'] for x in pred}==ids
            assert all(1<=x['category_id']<=10 and 0<=x['score']<=1 for x in pred)
            b=read(base/'k30/infer/DENS_SF/val'/(mode+'.metrics.json'))
            delta={k:round(m['@100'][k]-b['@100'][k],2) for k in ('mAP','APs','AP50','AP75','APm','APl')}
            result['results'][key]=dict(metrics=m,delta_vs_standard_K30=delta,seconds=log['seconds'],detections=len(pred))
            print(key,delta)
    (root/f'docs/v3/{tag}_dens.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':verify(sys.argv[1])
