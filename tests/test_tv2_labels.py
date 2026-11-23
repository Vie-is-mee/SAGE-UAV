import pytest
from sage_uav.labels import iou,match_score,refine_labels,unflip_predictions,compare_reference,detection_f1

LAYOUT=[{"class_id":1,"box":[10,10,18,18]}]
PRED=[{"class_id":1,"box":[12,10,20,18],"confidence":.95}]

def test_tiny_iou():
    assert iou([0,0,8,8],[2,0,10,8])==pytest.approx(.6)

def test_scale_match_decreases_with_distance():
    a=[0,0,8,8]
    assert match_score(a,[1,0,9,8])>match_score(a,[3,0,11,8])

def test_unflip():
    x=unflip_predictions([{"class_id":1,"box":[100,20,110,30],"confidence":.9}],128)
    assert x[0]["box"]==[18,20,28,30]

def test_adjust_stable():
    o=refine_labels(LAYOUT,PRED,PRED)
    assert o["counts"]=={"KEEP":0,"ADJUST":1,"REVIEW":0}

def test_missing_flip_review():
    assert refine_labels(LAYOUT,PRED)["counts"]["REVIEW"]==1
    assert refine_labels(LAYOUT,PRED,mode="scale_only")["counts"]["ADJUST"]==1

def test_far_flip_review():
    far=[{"class_id":1,"box":[90,90,98,98],"confidence":.9}]
    assert refine_labels(LAYOUT,PRED,far)["counts"]["REVIEW"]==1

def test_flip_confidence_mismatch():
    weak=[dict(PRED[0],confidence=.1)]
    assert refine_labels(LAYOUT,PRED,weak)["counts"]["REVIEW"]==1

def test_no_auto_add():
    p=PRED+[{"class_id":3,"box":[50,50,60,60],"confidence":.9}]
    assert refine_labels(LAYOUT,p,p)["counts"]["REVIEW"]==1

def test_unique_prediction_matching():
    two=LAYOUT+[{"class_id":1,"box":[11,10,19,18]}]
    o=refine_labels(two,PRED,PRED)
    assert o["counts"]["REVIEW"]==1

def test_invalid_box_rejected():
    with pytest.raises(ValueError):
        refine_labels([{"class_id":1,"box":[0,0,0,3]}],[])

def test_class_mismatch_review():
    other=[{"class_id":4,"box":PRED[0]["box"],"confidence":.95}]
    assert refine_labels(LAYOUT,other,other)["counts"]["REVIEW"]==2

def test_reference_f1():
    result=refine_labels(LAYOUT,PRED,PRED)
    score=compare_reference(LAYOUT,result,PRED)
    assert score["after"]["f1"]==1
    assert "APs" not in score

def test_f1_penalizes_extra_box():
    x=detection_f1(LAYOUT,LAYOUT+[{"class_id":3,"box":[50,50,60,60]}])
    assert (x["tp"],x["fp"],x["fn"])==(1,1,0)
