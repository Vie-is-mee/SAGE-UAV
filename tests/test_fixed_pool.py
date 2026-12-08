from scripts.build_fixed_pool import make_fixed

def test_full_pool_includes_review():
    rows=[dict(image_id=str(i),origin='synthetic',source_split='train_fit',source_image_ids=[1],
               label_quality=.4,consistency=.5,class_balance=.7) for i in range(3)]
    m={'real_image_ids':['1','2'],'synthetic':rows[:1],'rejected':rows[1:]}
    p=make_fixed(m,epochs=12,steps=3,batch=4)
    assert p['available_synthetic']==3 and p['total_optimizer_steps']==36
    assert p['synthetic_sample_budget']==43
