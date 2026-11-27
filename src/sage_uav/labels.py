"""TV2 improvement ②: conservative scale-aware, stability-gated label refinement.

This is an LR-style PROXY, NOT a reproduction of UAVGen Algorithm 1.
Detections are uncertain proposals, not ground-truth labels.
"""
from __future__ import annotations
import math

def checked_box(box):
    if not isinstance(box,(list,tuple)) or len(box)!=4 or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in box):
        raise ValueError("box must contain four finite coordinates")
    x1,y1,x2,y2=map(float,box)
    if min(x1,y1)<0 or x2<=x1 or y2<=y1:
        raise ValueError("box must have nonnegative, nonempty coordinates")
    return [x1,y1,x2,y2]

def area(box):
    return (box[2]-box[0])*(box[3]-box[1])

def center(box):
    return ((box[0]+box[2])/2,(box[1]+box[3])/2)

def iou(a,b):
    width=max(0,min(a[2],b[2])-max(a[0],b[0]))
    height=max(0,min(a[3],b[3])-max(a[1],b[1]))
    overlap=width*height
    return overlap/(area(a)+area(b)-overlap)

def match_score(a,b,eta=.6):
    scale=max(1,math.sqrt(area(a)))
    distance=math.dist(center(a),center(b))
    return eta*iou(a,b)+(1-eta)*math.exp(-distance**2/(2*(.5*scale)**2))

def validate(rows,prediction=False):
    if not isinstance(rows,list):
        raise ValueError("rows must be list")
    output=[]
    for row in rows:
        if not isinstance(row,dict) or type(row.get("class_id")) is not int or row["class_id"] not in range(1,11):
            raise ValueError("invalid class id; expected VisDrone 1..10")
        entry=dict(row,box=checked_box(row.get("box")))
        if prediction:
            conf=entry.get("confidence")
            if not isinstance(conf,(float,int)) or not math.isfinite(conf) or not 0<=conf<=1:
                raise ValueError("prediction confidence must be a number in [0,1]")
        output.append(entry)
    return output

def unflip_predictions(rows,width):
    if not isinstance(width,(float,int)) or not math.isfinite(width) or width<=0:
        raise ValueError("invalid image width")
    output=[]
    for row in validate(rows,True):
        x1,y1,x2,y2=row["box"]
        if x2>width:raise ValueError("predicted box outside image")
        output.append(dict(row,box=[width-x2,y1,width-x1,y2]))
    return output

def size_group(box):
    scale=math.sqrt(area(box))
    return "tiny" if scale<16 else "small" if scale<32 else "other"

def refine_labels(layout,predictions,flipped_predictions=None,mode="full",image_id="unknown",min_conf=.7,min_match=.42,class_thresholds=None):
    modes=("lr_proxy","scale_only","stability_only","full")
    if mode not in modes:raise ValueError("invalid mode")
    if not 0<=min_conf<=1 or not 0<=min_match<=1:raise ValueError("invalid thresholds")
    layout=validate(layout);predictions=validate(predictions,True)
    flip=validate(flipped_predictions,True) if flipped_predictions is not None else None
    class_thresholds=class_thresholds or {}
    use_size=mode in ("scale_only","full")
    use_stability=mode in ("stability_only","full")
    # Greedy, globally unique matches only, so one prediction cannot fix two annotations.
    pairs=[]
    for i,src in enumerate(layout):
        for j,p in enumerate(predictions):
            if src["class_id"]!=p["class_id"]:continue
            score=match_score(src["box"],p["box"]) if use_size else iou(src["box"],p["box"])
            if score>=min_match:pairs.append((score,i,j))
    pairs.sort(key=lambda x:(-x[0],x[1],x[2]))
    taken_src=set();taken_pred=set();matches={}
    for score,i,j in pairs:
        if i not in taken_src and j not in taken_pred:
            matches[i]=(score,j);taken_src.add(i);taken_pred.add(j)
    # Independently pair flipped detections one-to-one.
    stable_info={}
    if flip is not None:
        fpairs=sorted(((iou(p["box"],q["box"]),j,k) for j,p in enumerate(predictions) for k,q in enumerate(flip) if p["class_id"]==q["class_id"]),key=lambda z:(-z[0],z[1],z[2]))
        used_a=set();used_b=set()
        for overlap,j,k in fpairs:
            if j in used_a or k in used_b:continue
            used_a.add(j);used_b.add(k)
            p,q=predictions[j],flip[k]
            distance=math.dist(center(p["box"]),center(q["box"]))/max(1,math.sqrt(area(p["box"])))
            conf_delta=abs(p["confidence"]-q["confidence"])
            stable_info[j]={"overlap":round(overlap,5),"stable":overlap>=.5 and distance<=.5 and conf_delta<=.2}
    decisions=[]
    for i,src in enumerate(layout):
        box=src["box"]
        d=dict(image_id=image_id,index=i,class_id=src["class_id"],old_box=box,new_box=box,size=size_group(box),action="REVIEW",reason="no_same_class_match",confidence=None,match=None,center_error=None,consistency=None,stable=False)
        if i in matches:
            score,j=matches[i];p=predictions[j]
            consistency=stable_info.get(j)
            d.update(confidence=p["confidence"],match=round(score,5),center_error=round(math.dist(center(box),center(p["box"])),5),consistency=consistency["overlap"] if consistency else None,stable=consistency["stable"] if consistency else False)
            if p["confidence"] < class_thresholds.get(src["class_id"],min_conf):
                d["reason"]="low_confidence"
            elif use_stability and not d["stable"]:
                d["reason"]="missing_or_unstable_flip"
            elif iou(box,p["box"])>=.88:
                d.update(action="KEEP",reason="aligned")
            else:
                d.update(action="ADJUST",reason="accepted_proposal",new_box=p["box"])
        decisions.append(d)
    for j,p in enumerate(predictions):
        if j not in taken_pred:
            decisions.append(dict(image_id=image_id,index=None,class_id=p["class_id"],old_box=None,new_box=p["box"],size=size_group(p["box"]),action="REVIEW",reason="unmatched_prediction_not_added",confidence=p["confidence"],match=None,center_error=None,consistency=None,stable=False))
    counts={k:sum(d["action"]==k for d in decisions) for k in ("KEEP","ADJUST","REVIEW")}
    return dict(image_id=image_id,mode=mode,counts=counts,decisions=decisions,warning="Proposals only. Requires independent human labels to evaluate; not original UAVGen LR.")

def detection_f1(reference,candidates,threshold=.5):
    reference=validate(reference);candidates=validate(candidates)
    matches=[]
    for i,a in enumerate(reference):
        for j,b in enumerate(candidates):
            if a["class_id"]==b["class_id"]:
                ov=iou(a["box"],b["box"])
                if ov>=threshold:matches.append((ov,i,j))
    matches.sort(key=lambda r:(-r[0],r[1],r[2]))
    a_set=set();b_set=set()
    for ov,i,j in matches:
        if i not in a_set and j not in b_set:a_set.add(i);b_set.add(j)
    tp=len(a_set);fp=len(candidates)-tp;fn=len(reference)-tp
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0
    return dict(tp=tp,fp=fp,fn=fn,precision=round(precision,6),recall=round(recall,6),f1=round(f1,6))

def compare_reference(layout,result,reference):
    accepted=[dict(class_id=d["class_id"],box=d["new_box"]) for d in result["decisions"] if d["action"] in ("KEEP","ADJUST")]
    return dict(mode=result["mode"],before=detection_f1(reference,layout),after=detection_f1(reference,accepted),accepted_count=len(accepted),review_count=result["counts"]["REVIEW"])
