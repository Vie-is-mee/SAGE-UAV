import os,json,hashlib,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
base=Path('I:/cs331_kaggle_out')
tmp=root/'kaggle/build/hr_flip'
tmp.mkdir(exist_ok=True)
ann=base/'k01/data/annotations/instances_val.json'
ck=base/'khiemvn/cs331-v3-tv1-hr-dens-2026/v1/runs/DENS/work/iter_4854.pth'
assert hashlib.sha256(ck.read_bytes()).hexdigest()==json.loads((root/'docs/v3/hr_dens.json').read_bytes())['weights']
names={i['file_name'] for i in json.loads(ann.read_bytes())['images']}
assert len(names)==548 and all(Path(n).name==n for n in names)
if not (tmp/'val.zip').exists():
    with zipfile.ZipFile(base/'e114_local/visdrone-dataset.zip') as z,zipfile.ZipFile(tmp/'val.zip','w') as o:
        for n in z.namelist():
            if 'DET-val/images/' in n and Path(n).name in names:o.writestr(Path(n).name,z.read(n))
with zipfile.ZipFile(tmp/'val.zip') as z:assert set(z.namelist())==names and len(z.namelist())==548 and z.testzip() is None
s=(root/'src/sliced_infer.py').read_text(encoding='utf-8-sig')
s=s.replace('    model = init_detector(', """    import os
    resize,=[x for x in cfg.test_dataloader.dataset.pipeline if x.type=='Resize']
    assert tuple(resize.scale)==(1333,800)
    if os.environ['EVAL_SCALE']=='large':
        resize.scale=(2000,1200)
    if os.environ['INNER']=='soft':
        cfg.model.test_cfg.nms=dict(type='soft_nms',method='gaussian',sigma=0.5,iou_threshold=0.6,min_score=0.001)
    print('EVAL',resize.scale,cfg.model.test_cfg.nms,flush=True)
    model = init_detector(""")
assert 'soft_nms' in s
compile(s,'eval_scale','exec')
(tmp/'eval_scale.py').write_text(s,encoding='utf8')
if __name__=='__main__' and os.getenv('RUN_INNER')=='yes':
    import modal
    assert os.environ['MODAL_PROFILE']=='anvi23052006'
    app=modal.App('cs331-tv1-hr-inner')
    image=(modal.Image.debian_slim(python_version='3.11').apt_install('libgl1','libglib2.0-0')
        .run_commands('pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121',
        'pip install "numpy<2" "setuptools<70" "opencv-python<4.11" mmcv==2.1.0 --only-binary mmcv -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html mmengine==0.10.4 mmdet==3.3.0 pycocotools ftfy regex',
        'python -c "from mmdet.apis import init_detector;from mmcv.ops import nms"'))
    for p,n in [(ck,'hr.pth'),(tmp/'val.zip','val.zip'),(tmp/'eval_scale.py','eval_scale.py'),(ann,'val.json'),(root/'src/eval_maxdets.py','eval_maxdets.py')]:
        image=image.add_local_file(p,'/job/'+n)
    @app.function(image=image,gpu='A100-40GB',timeout=1800,retries=0,max_containers=1,scaledown_window=2,cpu=4,serialized=True)
    def run_inner():
        import os,subprocess,sys,mmdet,torch
        os.chdir('/job')
        sys.path.insert(0,'/job')
        assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name()
        with zipfile.ZipFile('val.zip') as z:z.extractall('/tmp/val')
        cfg=Path(mmdet.__file__).parent/'.mim/configs/gfl/gfl_r50_fpn_1x_coco.py'
        Path('/tmp/hr.py').write_text(f"_base_={str(cfg)!r}\nmodel=dict(bbox_head=dict(num_classes=10))\n")
        import gzip
        results={}
        os.environ['INNER']='soft'
        for scale in ('standard','large'):
            os.environ['EVAL_SCALE']=scale
            subprocess.run([sys.executable,'eval_scale.py',*'--ann val.json --img-dir /tmp/val --config /tmp/hr.py --checkpoint hr.pth --mode sliced --grid 2 --overlap 0.2 --out /tmp/pred.json'.split()],check=True)
            meta=json.loads(Path('/tmp/pred.json.meta.json').read_bytes())
            assert meta['images']==548 and meta['passes']==2740
            results[scale]=(meta,gzip.compress(Path('/tmp/pred.json').read_bytes(),compresslevel=1))
        return results
    with modal.enable_output(),app.run():
        r=run_inner.remote()
    import gzip
    for scale,(meta,data) in r.items():
        out=tmp/'inner'/scale/'val'
        out.mkdir(parents=True,exist_ok=True)
        (out/'sliced.bbox.json').write_bytes(gzip.decompress(data))
        (out/'meta.json').write_text(json.dumps(meta))
        print(scale,meta)
