"""Map by physical stride. P2-only parameters keep MMDetection initialisation."""
import re
def remap(weights):
    out={}
    for k,w in weights.items():
        key=re.sub(r'^(neck\.(?:lateral_convs|fpn_convs)|bbox_head\.scales)\.(\d+)\.',
                   lambda m:f'{m[1]}.{int(m[2])+1}.', k)
        assert key not in out
        out[key]=w
    for prefix,n in [('neck.lateral_convs',3),('neck.fpn_convs',5),('bbox_head.scales',5)]:
        assert {int(k.split('.')[2]) for k in out if k.startswith(prefix+'.')}==set(range(1,n+1))
    return out

if __name__=='__main__':
    from pathlib import Path
    import torch,hashlib,json
    assert torch.cuda.device_count()==2
    src,=Path('/kaggle/input').rglob('runs/A1_1/work/iter_9708.pth')
    weights=torch.load(src,map_location='cpu')['state_dict']
    mapped=remap(weights)
    torch.save(dict(state_dict=mapped),'/tmp/p2.pth')
    Path('warm.json').write_text(json.dumps(dict(source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),keys=len(mapped))))
