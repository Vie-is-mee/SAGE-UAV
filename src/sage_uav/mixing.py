"""TV2 improvement ④: quality-gated curriculum with identical sample budgets."""
from __future__ import annotations
import math
import random
from collections import Counter

WEIGHTS={"label_quality":.5,"consistency":.35,"class_balance":.15}
MODES=("real_only","fixed","quality_only","curriculum_only","full","cooloff")

def quality_score(item):
    for k in WEIGHTS:
        if k not in item:raise ValueError("Missing measured quality field: "+k)
        v=item[k]
        if not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1:
            raise ValueError(k+" must be finite in [0,1]")
    return round(sum(item[k]*w for k,w in WEIGHTS.items()),6)

def _check_sources(items,allow_demo=False):
    permitted={"train","train_fit","train_monitor"}
    if allow_demo:permitted.add("demo_train")
    seen=set()
    for s in items:
        if s.get("origin")!="synthetic":raise ValueError("wrong origin")
        if s.get("source_split") not in permitted:raise ValueError("val/test/unknown source forbidden")
        if not s.get("source_image_ids"):raise ValueError("missing source image provenance")
        if "image_id" not in s or str(s["image_id"]) in seen:raise ValueError("duplicate or missing image_id")
        seen.add(str(s["image_id"]))
        quality_score(s)

def _allocate(slots,ratios,target):
    """Apportion exact synthetic budget without violating per-epoch capacity."""
    exact=[slots*r for r in ratios]
    counts=[int(math.floor(v)) for v in exact]
    rest=target-sum(counts)
    if rest>0:
        order=sorted(range(len(exact)),key=lambda i:(-(exact[i]-counts[i]),i))
        while rest:
            progress=False
            for i in order:
                if counts[i]<slots:
                    counts[i]+=1;rest-=1;progress=True
                    if rest==0:break
            if not progress:raise ValueError("quota exceeds capacity")
    elif rest<0:
        order=sorted(range(len(exact)),key=lambda i:(exact[i]-counts[i],i))
        while rest:
            progress=False
            for i in order:
                if counts[i]>0:
                    counts[i]-=1;rest+=1;progress=True
                    if rest==0:break
            if not progress:raise ValueError("invalid quota")
    return counts

def build_schedule(real_image_ids,synthetic,epochs=12,steps_per_epoch=100,batch_size=2,
                   mode="full",min_quality=.65,fixed_ratio=.3,seed=42,allow_demo=False):
    if mode not in MODES:raise ValueError("invalid mode")
    if not isinstance(real_image_ids,list) or not real_image_ids:raise ValueError("real train ids required")
    if any(type(v)!=int or v<1 for v in (epochs,steps_per_epoch,batch_size)):
        raise ValueError("epochs,steps,batch must be positive integers")
    if not 0<=min_quality<=1 or not 0<=fixed_ratio<=1:raise ValueError("invalid thresholds")
    _check_sources(synthetic,allow_demo)
    scored=[dict(s,quality=quality_score(s)) for s in synthetic]
    eligible=[s for s in scored if s["quality"]>=min_quality]
    source=eligible if mode in ("quality_only","full") else scored
    if mode!="real_only" and fixed_ratio>0 and not source:
        raise ValueError("No eligible synthetic images. Never change budget silently.")
    slots=steps_per_epoch*batch_size
    target=round(epochs*slots*fixed_ratio) if mode!="real_only" else 0
    if mode in ("curriculum_only","full"):
        tent=[1-abs(2*(e+.5)/epochs-1) for e in range(epochs)]
        mean=sum(tent)/epochs
        amplitude=min(.4,2*min(fixed_ratio,1-fixed_ratio))
        ratios=[fixed_ratio+amplitude*(v-mean) for v in tent]
    elif mode=="cooloff":
        # B2-v2 monotonic mosaic cool-off: enrich during the first 2/3 (pre-LR-decay),
        # then 0% synthetic (100% clean real UAV images) during the final 1/3 LR-decay epochs.
        warm_epochs=max(1,round(epochs*8/12))
        warm_ratio=min(1.0,fixed_ratio*epochs/warm_epochs)
        ratios=[warm_ratio if e<warm_epochs else 0.0 for e in range(epochs)]
    else:
        ratios=[fixed_ratio if mode!="real_only" else 0.]*epochs
    counts=_allocate(slots,ratios,target)
    rng=random.Random(seed)
    real_pool=[];syn_pool=[]
    def next_balanced(pool,items):
        if not pool:
            pool.extend(items);rng.shuffle(pool)
        return pool.pop()
    summary=[];schedule=[];usage=Counter()
    for epoch,nsynth in enumerate(counts,1):
        flags=[True]*nsynth+[False]*(slots-nsynth);rng.shuffle(flags)
        for step in range(1,steps_per_epoch+1):
            batch=[]
            for synth in flags[(step-1)*batch_size:step*batch_size]:
                if synth:
                    if mode=="cooloff":
                        row=next_balanced(syn_pool,source)
                    else:
                        row=(rng.choices(source,weights=[max(s["quality"],1e-8) for s in source])[0]
                             if mode in ("quality_only","full") else rng.choice(source))
                    key=str(row["image_id"]);usage[key]+=1
                    batch.append(dict(kind="synthetic",image_id=key,quality=row["quality"],sample_weight=row["quality"]))
                else:
                    rid=next_balanced(real_pool,real_image_ids) if mode=="cooloff" else rng.choice(real_image_ids)
                    batch.append(dict(kind="real",image_id=str(rid),quality=1.0,sample_weight=1.0))
            schedule.append(dict(epoch=epoch,step=step,samples=batch))
        summary.append(dict(epoch=epoch,synthetic_samples=nsynth,real_samples=slots-nsynth,total_samples=slots,synthetic_fraction=round(nsynth/slots,6)))
    weights=[]
    used={str(row["image_id"]) for row in source}
    for row in scored:
        key=str(row["image_id"])
        weights.append(dict(image_id=key,label_quality=row["label_quality"],consistency=row["consistency"],
                            class_balance=row["class_balance"],quality=row["quality"],
                            accepted=row["quality"]>=min_quality,weight=row["quality"] if key in used else 0.,
                            stage="train",times_selected=usage[key]))
    assert len(schedule)==epochs*steps_per_epoch
    assert sum(x["synthetic_samples"] for x in summary)==target
    return dict(mode=mode,seed=seed,epochs=epochs,steps_per_epoch=steps_per_epoch,batch_size=batch_size,
                total_optimizer_steps=epochs*steps_per_epoch,total_samples=epochs*slots,
                synthetic_sample_budget=target,available_synthetic=len(scored),
                quality_eligible=len(eligible),quality_below_threshold=len(scored)-len(eligible),
                quality_rejected=len(scored)-len(source),quality_weights=weights,
                epoch_summary=summary,schedule=schedule,
                warning="Schedule only; no MMDetection adapter, no GFL training, no APs/mAP measured.")
