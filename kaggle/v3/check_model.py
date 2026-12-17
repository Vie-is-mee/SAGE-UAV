"""Local CPU validation of the two project notebook payloads, without Kaggle."""
import json,ast,tempfile,sys,base64,zlib,subprocess
from pathlib import Path
import torch
from mmengine.config import Config
from mmdet.utils import register_all_modules
from mmdet.registry import MODELS
register_all_modules()
sys.path.insert(0,str(Path(__file__).resolve().parent))
from warm import remap
for variant in ('p2','p2rb'):
    book,=Path('kaggle/build').glob('cs331-v3-tv1-'+variant+'-sf-2026/*.ipynb')
    tree=ast.parse(''.join(json.loads(book.read_bytes())['cells'][1]['source']))
    files=ast.literal_eval(next(n for n in tree.body if isinstance(n,ast.For)).iter.func.value)
    with tempfile.TemporaryDirectory() as d:
        sys.path.insert(0,d)
        for f in ('kaggle/make_config.py','src/level_balance.py'):
            if f in files:
                p=Path(d)/f
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(zlib.decompress(base64.b64decode(files[f])))
        for neck in ('p3','p2'):
            cfg=Path(d)/'cfg.py'
            subprocess.run([sys.executable,'-B',str(Path(d)/'kaggle/make_config.py'),'--out',str(cfg),'--neck',neck,*'--train-ann a --train-img b --val-ann c --val-img d --max-iters 4854 --gpus 2'.split()],check=True,stdout=subprocess.DEVNULL)
            c=Config.fromfile(str(cfg))
            assert c.model.bbox_head.num_classes==10
            model=MODELS.build(c.model)
            if neck=='p3':
                old=remap(model.state_dict())
                del model
                continue
            missing,extra=model.load_state_dict(old,strict=False)
            assert not extra and len(missing)==5 and all('.0.' in k for k in missing),missing
            model.eval()
            with torch.no_grad():
                a,b=model.bbox_head(model.extract_feat(torch.zeros(1,3,128,128)))
            assert [x.shape[-1] for x in a]==[32,16,8,4,2,1]
            print(variant,type(model.bbox_head).__name__,missing,sum(x.numel() for x in model.parameters()))
            from mmengine.structures import InstanceData
            model.train()
            torch.manual_seed(2026)
            a,b=model.bbox_head(model.extract_feat(torch.randn(2,3,128,128)))
            labels=[InstanceData(bboxes=torch.tensor([[30.,30.,42.,42.],[45.,60.,99.,98.]]),labels=torch.tensor([6,8])) for _ in range(2)]
            meta=[dict(img_shape=(128,128),pad_shape=(128,128),batch_input_shape=(128,128)) for _ in labels]
            loss=model.bbox_head.loss_by_feat(a,b,labels,meta)
            assert all(len(v)==6 for v in loss.values())
            total=sum(sum(v) for v in loss.values())
            total.backward()
            grad=model.neck.lateral_convs[0].conv.weight.grad
            assert torch.isfinite(total) and torch.isfinite(grad).all() and grad.abs().sum()>0
            print(variant,'finite backward OK',float(total.detach()),float(grad.norm()))
            del model,old
        sys.path.remove(d)
