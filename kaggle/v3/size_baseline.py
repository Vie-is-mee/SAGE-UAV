"""VAL diagnostic only. COCO matches in original pixel area bins, global cap 100."""
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json,sys,numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from src.eval_maxdets import cap_per_image
base=Path('I:/cs331_kaggle_out')
gt=COCO(str(base/'k01/data/annotations/instances_val.json'))
runs=[('SF_T','k25/infer/SF_T'),('DENS_SF','k30/infer/DENS_SF')]
if len(sys.argv)>1:
    runs=[]
    for tag in sys.argv[1:]:
        assert tag in ('p2', 'p2rb', 'dcn', 'hr')
        if tag in ('p2', 'p2rb'):
            ref='khiemvn/cs331-v3-tv1-'+tag+'-sf-2026'
            raw=base/ref/'v2/infer/P2SF/val/sliced.metrics.json'
            check=root/'kaggle/build'/ref.split('/')[1]/'metrics2/v3_report.json'
            assert json.loads(raw.read_bytes())==json.loads(check.read_bytes())['sliced']
            runs.append((tag, ref+'/v2/infer/P2SF'))
        else:
            ref='khiemvn/cs331-v3-tv1-'+tag+'-dens-2026'
            raw=base/ref/'v1/infer/standard/val/sliced.metrics.json'
            report=json.loads((base/ref/'v1/dens_report.json').read_bytes())
            assert json.loads(raw.read_bytes())==report['standard/sliced']
            runs.append((tag, ref+'/v1/infer/standard'))
for name,sub in runs:
    folder=base/sub/'val'
    pred=cap_per_image(json.loads((folder/'sliced.bbox.json').read_bytes()),100)
    assert {x['image_id'] for x in pred}==set(gt.getImgIds())
    e=COCOeval(gt,gt.loadRes(pred),'bbox')
    e.params.areaRng=[[0,1e10],[0,64-1e-6],[64,256-1e-6],[256,1024-1e-6],[1024,1e10]]
    e.params.areaRngLbl=['all','<8','8-16','16-32','32+']
    e.evaluate()
    e.accumulate()
    out={}
    for i,bin in enumerate(e.params.areaRngLbl):
        p=e.eval['precision'][:,:,:,i,-1]
        r=e.eval['recall'][0,:,i,-1]
        out[bin]={'AP':round(float(100*p[p>=0].mean()),2),'macro_recall50':round(float(100*r[r>=0].mean()),2),'classes':int((r>=0).sum())}
    print(name,out)
    assert abs(out['all']['AP']-json.loads((folder/'sliced.metrics.json').read_bytes())['@100']['mAP'])<.02
    (root/f'docs/v3/{name}_size.json').write_text(json.dumps(out,indent=2))
