import pytest
from scripts.materialize_b1_v2 import apply_adjustments

def test_conservative_preservation():
    c={'images':[{'id':1,'width':20,'height':20}], 'annotations':[
       {'id':1,'image_id':1,'category_id':2,'bbox':[2,2,5,5],'area':25},
       {'id':2,'image_id':1,'category_id':2,'bbox':[1,1,3,3],'area':9}]}
    row={'source_annotation_id':'1','image_id':'1','class_id':'2','action':'ADJUST','old_box':'[2,2,7,7]','new_box':'[3,3,8,8]'}
    out,n=apply_adjustments(c,[row,{'action':'REVIEW'}])
    assert n==1 and len(out['annotations'])==2
    assert out['annotations'][0]['bbox']==[3,3,5,5]
    assert out['annotations'][1]==c['annotations'][1]
    assert c['annotations'][0]['bbox']==[2,2,5,5]
    with pytest.raises(ValueError): apply_adjustments(c,[dict(row,new_box='[3,3,30,30]')])
    with pytest.raises(ValueError): apply_adjustments(c,[row,row])
