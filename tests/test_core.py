import tempfile,json
from pathlib import Path
from PIL import Image
from src.region_sampler import Box,Region,select_regions,transform_boxes,coverage_metrics
from src.visdrone import convert_split,CLASSES

def test_transform_and_boundary():
    b=Box(100,100,8,9,4)
    assert Region(0,0,256).contains(b)
    assert not Region(105,105,256).contains(b)
    out=transform_boxes([b],Region(20,20,256))
    assert len(out)==1 and (out[0].x,out[0].y)==(80,80)

def test_budget_reproducibility():
    boxes=[Box(i*20+4,i*12+4,8,8,(i%3)+1) for i in range(18)]
    for method in ('random','density','adaptive'):
        a=select_regions(boxes,768,600,3,256,method,42)
        b=select_regions(boxes,768,600,3,256,method,42)
        assert a==b and len(a)==3
        m=coverage_metrics(boxes,a)
        assert 0<=m['tiny_coverage']<=1

def test_visdrone_conversion_ignore_and_box_clipping():
    with tempfile.TemporaryDirectory() as t:
        raw=Path(t)/'raw';(raw/'images').mkdir(parents=True);(raw/'annotations').mkdir()
        Image.new('RGB',(100,80)).save(raw/'images'/'demo.jpg')
        (raw/'annotations'/'demo.txt').write_text('10,20,8,6,1,4,0,0\n1,1,5,5,0,4,0,0\n95,72,12,12,1,1,0,0\n0,0,3,3,1,11,0,0\n')
        r=convert_split(str(raw),str(Path(t)/'out'),'train')
        j=json.loads(Path(r['output']).read_text())
        assert len(CLASSES)==10
        assert r['images']==1 and r['objects']==2 and r['crowd_regions']==2
        normal=[a for a in j['annotations'] if not a['iscrowd']]
        crowd=[a for a in j['annotations'] if a['iscrowd']]
        assert normal[1]['bbox']==[95,72,5,8]
        # each ignore/others region is duplicated for all 10 classes so COCOeval ignores it per class
        assert len(crowd)==20 and {a['category_id'] for a in crowd}==set(range(1,11))
        assert r['image_placement']=='none'
