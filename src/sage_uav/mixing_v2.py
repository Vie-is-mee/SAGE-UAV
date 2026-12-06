"""Exploratory B2-v2 schedule. Keep the fixed run's ordered real draws.
All quality and scale statistics come from TRAIN-FIT-derived R1 labels.
No loss weighting; no validation-driven thresholds.
"""
import math, random, statistics
from collections import Counter, defaultdict


def build_soft_coverage_schedule(base, coco, rows, mode='soft_decay', seed=2026,
                                 epsilon=.5, tau=1., cap_factor=1.5):
    if mode not in ('soft_fixed','soft_decay'):
        raise ValueError('unsupported mode')
    if not 0 < epsilon <= 1 or tau <= 0 or cap_factor < 1:
        raise ValueError('invalid sampling parameters')
    E, S, B = (base[k] for k in ('epochs','steps_per_epoch','batch_size'))
    slots=E*S*B; target=base['synthetic_sample_budget']; ratio=target/slots
    q={str(r['image_id']):float(r['quality_proxy']) for r in rows}
    ids={str(i['id']) for i in coco['images']}
    if len(q)!=len(rows) or ids!=set(q) or len(ids)<3 or any(not math.isfinite(v) or not 0<=v<=1 for v in q.values()):
        raise ValueError('invalid quality pool')
    if any(r.get('source_split')!='train_fit' or not r.get('source_image_ids') for r in rows):
        raise ValueError('invalid provenance')
    obj=Counter(); small=Counter(); tiny=Counter()
    for a in coco['annotations']:
        if a.get('iscrowd',0): continue
        k=str(a['image_id']); w,h=a['bbox'][2:4]
        if k not in ids or not (w>0 and h>0): raise ValueError('invalid COCO annotation')
        obj[k]+=1; small[k]+=w*h<32**2; tiny[k]+=w*h<16**2
    if any(obj[k]==0 for k in ids): raise ValueError('empty image')
    # Equal-size tertiles; deterministic ties by image ID, no VAL usage.
    ordered=sorted(ids,key=lambda k:(small[k]/obj[k],k))
    groups=[ordered[len(ordered)*j//3:len(ordered)*(j+1)//3] for j in range(3)]
    def apportion(exact,total):
        counts=[math.floor(v) for v in exact]
        rest=total-sum(counts)
        if not 0<=rest<=len(counts): raise ValueError('quota invalid')
        for j in sorted(range(len(exact)),key=lambda j:(-(exact[j]-counts[j]),j))[:rest]: counts[j]+=1
        return counts
    group_quota=apportion([target*len(g)/len(ids) for g in groups],target)
    cap=max(1,math.ceil(cap_factor*target/len(ids)))
    rng=random.Random(seed+37011); usage=Counter(); synth_stream=[]; details=[]
    for gi,(g,quota) in enumerate(zip(groups,group_quota)):
        mu=statistics.mean(q[k] for k in g); std=statistics.pstdev(q[k] for k in g)
        z=[(q[k]-mu)/(std+1e-6) for k in g]; maxz=max(z)
        a=[math.exp((x-maxz)/tau) for x in z]; denom=sum(a)
        p=[(1-epsilon)*v/denom+epsilon/len(g) for v in a]
        if quota>cap*len(g): raise ValueError('cap infeasible')
        # Coverage guarantee for full run; smoke budget may be smaller than pool.
        if quota>=len(g):
            for k in g: synth_stream.append(k); usage[k]+=1
            remaining=quota-len(g)
        else: remaining=quota
        for _ in range(remaining):
            weights=[v if usage[k]<cap else 0. for k,v in zip(g,p)]
            k=rng.choices(g,weights=weights,k=1)[0]; synth_stream.append(k); usage[k]+=1
        details.extend({'image_id':k,'stratum':gi,'frac_small':small[k]/obj[k],
                        'quality':q[k],'within_group_z':zz,'initial_probability_within_group':pp,
                        'times_selected':usage[k]} for k,zz,pp in zip(g,z,p))
    rng.shuffle(synth_stream)
    real_stream=[str(s['image_id']) for step in base['schedule'] for s in step['samples'] if s['kind']=='real']
    assert len(real_stream)==slots-target and len(synth_stream)==target
    # Soft-fixed retains even the original fixed batch-type flags. Soft-decay only changes flags.
    if mode=='soft_fixed':
        flags=[s['kind']=='synthetic' for step in base['schedule'] for s in step['samples']]
    else:
        # Center at exact global ratio. For 30%, 40% -> 20%; apportion exact total.
        amplitude=min(.1,ratio,1-ratio)
        phase_ratios=[ratio+amplitude*(1-2*j/max(1,E-1)) if E>1 else ratio for j in range(E)]
        phase_counts=apportion([S*B*r for r in phase_ratios],target)
        flags=[]
        for n in phase_counts:
            ff=[True]*n+[False]*(S*B-n); rng.shuffle(ff); flags.extend(ff)
    assert len(flags)==slots and sum(flags)==target
    si=iter(synth_stream); ri=iter(real_stream); schedule=[]; summary=[]
    for ep in range(E):
        n=0
        for step in range(S):
            batch=[]
            start=(ep*S+step)*B
            for synthetic in flags[start:start+B]:
                if synthetic:
                    k=next(si); n+=1; batch.append(dict(kind='synthetic',image_id=k,quality=q[k],sample_weight=1.0))
                else: batch.append(dict(kind='real',image_id=next(ri),quality=1.0,sample_weight=1.0))
            schedule.append(dict(epoch=ep+1,step=step+1,samples=batch))
        summary.append(dict(epoch=ep+1,synthetic_samples=n,real_samples=S*B-n,total_samples=S*B,synthetic_fraction=round(n/(S*B),6)))
    assert max(usage.values(),default=0)<=cap
    if target>=len(ids): assert set(usage)==ids
    assert [s['image_id'] for st in schedule for s in st['samples'] if s['kind']=='real']==real_stream
    policy=dict(mode=mode,epsilon=epsilon,tau=tau,cap_factor=cap_factor,cap=cap,group_sizes=list(map(len,groups)),group_quota=group_quota,
                unique_synthetic=len(usage),min_repeats=min(usage.values(),default=0),max_repeats=max(usage.values(),default=0),
                tiny_per_synthetic_draw=sum(usage[k]*tiny[k] for k in ids)/max(1,target),
                small_per_synthetic_draw=sum(usage[k]*small[k] for k in ids)/max(1,target),
                real_stream='exact ordered real IDs from pinned fixed schedule',full_coverage=target>=len(ids),
                warning='Teacher agreement proxy only; no measured AP benefit; sample_weight not used as loss weight')
    return dict(mode=mode,seed=seed,epochs=E,steps_per_epoch=S,batch_size=B,total_optimizer_steps=E*S,total_samples=slots,
                synthetic_sample_budget=target,available_synthetic=len(ids),quality_eligible=len(ids),quality_rejected=0,quality_below_threshold=0,
                quality_weights=details,epoch_summary=summary,schedule=schedule,policy=policy)
