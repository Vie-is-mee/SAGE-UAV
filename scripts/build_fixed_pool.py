"""Create a Fixed schedule from all audited images, including REVIEW rows."""
import argparse,json
from pathlib import Path
from src.sage_uav.mixing import build_schedule

def make_fixed(manifest, epochs=12, steps=809, batch=8, ratio=.3, seed=2026):
    rows=list(manifest.get('synthetic',[]))+list(manifest.get('rejected',[]))
    if not rows or any(r.get('source_split')!='train_fit' for r in rows):
        raise ValueError('Full TRAIN-FIT-derived audited quality pool required')
    return build_schedule(manifest['real_image_ids'],rows,epochs=epochs,steps_per_epoch=steps,
                          batch_size=batch,mode='fixed',fixed_ratio=ratio,seed=seed)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    out=make_fixed(json.loads(Path(a.manifest).read_text(encoding='utf-8')))
    dst=Path(a.out);dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(out,ensure_ascii=False),encoding='utf-8')
if __name__=='__main__':main()
