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
for variant in ('dcn','hr'):
    book,=Path('kaggle/build').glob('cs331-v3-tv1-'+variant+'-dens-2026/*.ipynb')
    tree=ast.parse(''.join(json.loads(book.read_bytes())['cells'][1]['source']))
    files=ast.literal_eval(next(n for n in tree.body if isinstance(n,ast.For)).iter.func.value)
    with tempfile.TemporaryDirectory() as d:
        sys.path.insert(0,d)
        for f in ('kaggle/make_config.py','src/level_balance.py'):
            if f in files:
                p=Path(d)/f
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(zlib.decompress(base64.b64decode(files[f])))
        cfg=Path(d)/'cfg.py'
        subprocess.run([sys.executable,'-B',str(Path(d)/'kaggle/make_config.py'),'--out',str(cfg),*'--train-ann a --train-img b --val-ann c --val-img d --max-iters 4854 --gpus 2'.split()],check=True,stdout=subprocess.DEVNULL)
        c=Config.fromfile(str(cfg))
        assert c.model.bbox_head.num_classes==10
        assert tuple(c.train_pipeline[2].scale)==((2000,1200) if variant=='hr' else (1333,800))
        r,=[x for x in c.test_dataloader.dataset.pipeline if x.type=='Resize']
        assert tuple(r.scale)==(1333,800)
        m=MODELS.build(c.model)
        assert sum('conv_offset.weight' in k for k in m.state_dict())==(13 if variant=='dcn' else 0)
        print(variant,sum(x.numel() for x in m.parameters()))
        del m
