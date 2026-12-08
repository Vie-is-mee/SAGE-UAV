import copy
import pytest
from sage_uav.mixing import quality_score,build_schedule

S=[
{"image_id":"s1","origin":"synthetic","source_split":"train","source_image_ids":["r1"],"label_quality":.95,"consistency":.9,"class_balance":.8},
{"image_id":"s2","origin":"synthetic","source_split":"train","source_image_ids":["r2"],"label_quality":.8,"consistency":.7,"class_balance":.6},
{"image_id":"s3","origin":"synthetic","source_split":"train","source_image_ids":["r3"],"label_quality":.1,"consistency":.1,"class_balance":.4}
]
KW=dict(epochs=8,steps_per_epoch=7,batch_size=3,fixed_ratio=.3,seed=42)

def test_quality_measured_only():
    assert quality_score(S[0])==pytest.approx(.91)
    with pytest.raises(ValueError):quality_score({"label_quality":.9})
    with pytest.raises(ValueError):quality_score(dict(S[0],consistency=float("nan")))

@pytest.mark.parametrize("split",["val","test","test-dev","unknown","demo_train"])
def test_split_rejects_leakage(split):
    with pytest.raises(ValueError):build_schedule(["r"],[dict(S[0],source_split=split)],**KW)

def test_demo_split_explicit():
    x=build_schedule(["r"],[dict(S[0],source_split="demo_train")],allow_demo=True,**KW)
    assert x["available_synthetic"]==1

def test_quality_filter():
    x=build_schedule(["r"],S,mode="full",**KW)
    assert x["quality_rejected"]==1
    assert next(t for t in x["quality_weights"] if t["image_id"]=="s3")["times_selected"]==0

def test_fixed_vs_full_budget():
    a=build_schedule(["r"],S,mode="fixed",**KW)
    b=build_schedule(["r"],S,mode="full",**KW)
    assert a["total_optimizer_steps"]==b["total_optimizer_steps"]==56
    assert a["synthetic_sample_budget"]==b["synthetic_sample_budget"]
    assert b["epoch_summary"][3]["synthetic_fraction"]>b["epoch_summary"][0]["synthetic_fraction"]

def test_reproducible_seed():
    assert build_schedule(["r"],S,mode="full",**KW)["schedule"]==build_schedule(["r"],S,mode="full",**KW)["schedule"]

def test_no_fake_fallback():
    with pytest.raises(ValueError):build_schedule(["r"],[S[2]],mode="full",**KW)

def test_real_only():
    x=build_schedule(["r"],[],mode="real_only",**KW)
    assert x["synthetic_sample_budget"]==0

def test_duplicate_ids_fail():
    with pytest.raises(ValueError):build_schedule(["r"],[S[0],copy.deepcopy(S[0])],**KW)

def test_100_percent_budget():
    x=build_schedule(["r"],S,mode="full",**dict(KW,fixed_ratio=1))
    assert x["synthetic_sample_budget"]==8*7*3

def test_invalid_budget():
    with pytest.raises(ValueError):build_schedule(["r"],S,epochs=0)


def test_cooloff_b2v2_schedule_and_balanced_sampling():
    real_ids = [f"r{i}" for i in range(20)]
    syn = [dict(image_id=f"s{i}", origin="synthetic", source_split="train",
                source_image_ids=[f"r{i % 20}"], label_quality=1.0, consistency=1.0, class_balance=1.0)
           for i in range(6)]
    out = build_schedule(real_ids, syn, epochs=12, steps_per_epoch=10, batch_size=8,
                         mode="cooloff", fixed_ratio=0.12, seed=2026)
    assert out["total_optimizer_steps"] == 120
    assert out["synthetic_sample_budget"] == round(12 * 80 * 0.12)
    # First 8 epochs enriched (~18%), last 4 epochs 0% synthetic (100% clean real)
    for ep in out["epoch_summary"][:8]:
        assert ep["synthetic_fraction"] > 0.15
    for ep in out["epoch_summary"][8:]:
        assert ep["synthetic_samples"] == 0
    # Balanced sampling: every real image used evenly (diff <= 1)
    from collections import Counter
    rc = Counter(row["image_id"] for st in out["schedule"] for row in st["samples"] if row["kind"] == "real")
    assert len(rc) == 20 and max(rc.values()) - min(rc.values()) <= 1
