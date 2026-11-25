import pytest
from src.region_sampler import Box
from src.region_v2 import select_regions_v2,metrics_v2
from src.hard_mining import classify_errors,select_hard_examples,iou_xywh


def test_region_selection_deterministic_and_bounded():
 b=[Box(x*25+3,y*28+4,8,7,1+(x+y)%3) for x in range(10) for y in range(7)]
 for method in ('random','density','scale_only','scale_context'):
  a=select_regions_v2(b,640,512,budget=3,size=256,method=method,seed=9)
  assert len(a)==3
  assert a==select_regions_v2(b,640,512,budget=3,size=256,method=method,seed=9)
  assert all(0<=r.x<=640-256 and 0<=r.y<=512-256 for r in a)
  assert 0 <= metrics_v2(b,a)['tiny_coverage']<=1


def test_region_tiny_priority_and_empty():
 b=[Box(10+i*14,10+i*13,7,7,2) for i in range(6)]
 r=select_regions_v2(b,512,512,budget=1,method='scale_context')
 assert metrics_v2(b,r)['tiny_covered']>0
 assert len(select_regions_v2([],512,512,budget=2))==2
 with pytest.raises(ValueError): select_regions_v2(b,512,512,budget=-1)


def test_hard_mining_errors_and_no_duplicate_positives():
 gt=[{'category_id':1,'bbox':[10,10,7,7]},{'category_id':2,'bbox':[40,40,20,20]}]
 p=[{'category_id':1,'bbox':[10,10,7,7],'score':.9},
    {'category_id':1,'bbox':[40,40,20,20],'score':.8}]
 r=classify_errors(gt,p)
 assert r['n_matched']==1
 assert r['errors']['wrong_class']==1
 assert r['score']>0
 assert iou_xywh([10,10,7,7],[10,10,7,7])==1


def test_hard_mining_monitor_ids_are_required_and_strategies():
 gt={'images':[{'id':1},{'id':2},{'id':3}],
     'annotations':[{'image_id':x,'category_id':1,'bbox':[x,0,7,7]} for x in (1,2,3)]}
 p=[{'image_id':1,'category_id':1,'bbox':[1,0,7,7],'score':.9}]
 for method in ('random','hard_only','balanced'):
  r=select_hard_examples(gt,p,[1,2,3],budget=2,method=method)
  assert len(r['selected_image_ids'])==2 and r['source_split']=='train-monitor'
 with pytest.raises(ValueError):select_hard_examples(gt,p,[9],budget=2)


def test_split_disjoint_cli(tmp_path):
 import subprocess,sys,json
 coco={'images':[{'id':i,'file_name':f'scene{i//2}_{i}.jpg'} for i in range(1,11)],
       'annotations':[{'image_id':i,'category_id':1,'bbox':[1,1,2,2]} for i in range(1,11)]}
 in_file=tmp_path/'instances_train.json';in_file.write_text(json.dumps(coco))
 out=tmp_path/'split'
 cmd=[sys.executable,'scripts/split_train_fit_monitor.py','--coco-train',str(in_file),
      '--out',str(out),'--group-regex',r'scene(\d+)_','--monitor-fraction','.25']
 subprocess.run(cmd,check=True,capture_output=True,text=True)
 fit=json.loads((out/'instances_train_fit.json').read_text())
 mon=json.loads((out/'instances_train_monitor.json').read_text())
 f={x['id'] for x in fit['images']};m={x['id'] for x in mon['images']}
 assert f.isdisjoint(m) and len(f|m)==10
 assert {x['file_name'].split('_')[0] for x in fit['images']}.isdisjoint(
        {x['file_name'].split('_')[0] for x in mon['images']})
