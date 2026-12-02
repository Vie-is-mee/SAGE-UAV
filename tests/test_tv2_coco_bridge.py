"""CPU integration checks of TV1 mosaic provenance, B1, B2, DDP sampler."""
import pytest
from sage_uav.tv2_coco import prepare_b1
from sage_uav.mixing import build_schedule
from sage_uav.tv2_sampler_core import planned_indices


def fixtures():
    fit={'images':[{'id':11,'file_name':'train001.jpg'},{'id':12,'file_name':'train002.jpg'}],
         'annotations':[{'id':1,'image_id':11,'category_id':4,'bbox':[1,1,10,10],'iscrowd':0}],
         'categories':[{'id':4,'name':'car'}]}
    synth={'images':[{'id':1,'file_name':'SYN_001.jpg','width':100,'height':100}],
           'annotations':[{'id':31,'image_id':1,'category_id':4,'bbox':[20,20,10,10],'iscrowd':0,'area':100},
                          {'id':32,'image_id':1,'category_id':4,'bbox':[80,80,5,5],'iscrowd':1,'area':25}],
           'categories':[{'id':4,'name':'car'}]}
    manifest=[{'image_path':'images/SYN_001.jpg',
               'sources':[{'file_name':'train001.jpg','region_xywh':[0,0,50,50]}],
               'generator_type':'copy_paste_mosaic'}]
    original=[{'image_id':1,'category_id':4,'bbox':[20,20,10,10],'score':.97}]
    flipped=[{'image_id':1,'category_id':4,'bbox':[70,20,10,10],'score':.96}]
    return fit,synth,manifest,original,flipped


def test_safe_manifest_and_explicit_pseudo():
    args=fixtures()
    result=prepare_b1(*args)
    assert result['audit']['accepted']==1
    assert 'pseudo_coco' not in result
    assert result['manifest']['synthetic'][0]['source_image_ids']==[11]
    assert result['manifest']['synthetic'][0]['source_split']=='train_fit'
    assert not result['metrics']
    pseudo=prepare_b1(*args,allow_pseudo=True)['pseudo_coco']
    assert len(pseudo['images'])==1 and len(pseudo['annotations'])==2
    assert sum(a['iscrowd'] for a in pseudo['annotations'])==1


def test_review_excludes_entire_image():
    fit,synth,manifest,original,flipped=fixtures()
    original[0]['bbox']=[40,40,10,10]
    result=prepare_b1(fit,synth,manifest,original,flipped,allow_pseudo=True)
    assert result['audit']['accepted']==0
    assert result['pseudo_coco']['images']==[]
    assert result['pseudo_coco']['annotations']==[]
    assert len(result['manifest']['rejected'])==1


def test_provenance_and_order_enforced():
    fit,synth,manifest,original,flipped=fixtures()
    manifest[0]['sources'][0]['file_name']='VALIDATION_IMAGE.jpg'
    with pytest.raises(ValueError,match='outside TRAIN-FIT'):
        prepare_b1(fit,synth,manifest,original,flipped)
    manifest[0]['sources'][0]['file_name']='train001.jpg'
    manifest[0]['image_path']='images/wrong.jpg'
    with pytest.raises(ValueError,match='mismatch'):
        prepare_b1(fit,synth,manifest,original,flipped)


def test_independent_human_reference_is_optional():
    fit,synth,manifest,original,flipped=fixtures()
    reference={**synth,'annotations':[{**synth['annotations'][0],'bbox':[22,20,10,10]}]}
    result=prepare_b1(fit,synth,manifest,original,flipped,reference=reference)
    assert result['audit']['human_reference']
    assert len(result['metrics'])==1
    assert 'after' in result['metrics'][0]


def test_b2_schedule_accepts_train_fit():
    result=prepare_b1(*fixtures())
    schedule=build_schedule(result['manifest']['real_image_ids'],
                            result['manifest']['synthetic'],epochs=2,steps_per_epoch=5,
                            batch_size=2,mode='full',fixed_ratio=.3)
    assert schedule['total_optimizer_steps']==10
    assert schedule['synthetic_sample_budget']==6


class FakeDataset:
    def __init__(self, ids):
        self.ids=ids
    def __len__(self):
        return len(self.ids)
    def get_data_info(self,i):
        return {'img_id':self.ids[i]}


class FakeConcat:
    def __init__(self):
        self.datasets=[FakeDataset([11,12]),FakeDataset([1])]


def test_ddp_exact_schedule_index_stream():
    o=prepare_b1(*fixtures())
    schedule=build_schedule(o['manifest']['real_image_ids'],
                            o['manifest']['synthetic'],epochs=3,steps_per_epoch=2,
                            batch_size=4,mode='full',fixed_ratio=.25)
    d=FakeConcat()
    a=planned_indices(schedule,d,2,rank=0,world_size=2)
    b=planned_indices(schedule,d,2,rank=1,world_size=2)
    assert len(a)==len(b)==12
    assert sum(i==2 for i in a+b)==schedule['synthetic_sample_budget']
    assert planned_indices(schedule,d,2,0,2)==a


def test_sampler_rejects_wrong_batch_or_filtered_image():
    o=prepare_b1(*fixtures())
    schedule=build_schedule(o['manifest']['real_image_ids'],
                            o['manifest']['synthetic'],epochs=2,steps_per_epoch=2,
                            batch_size=4,mode='full',fixed_ratio=.25)
    with pytest.raises(ValueError,match='global batch'):
        planned_indices(schedule,FakeConcat(),3,0,2)
    d=FakeConcat()
    d.datasets[1]=FakeDataset([])
    with pytest.raises(ValueError,match='COCO filtering'):
        planned_indices(schedule,d,2,0,2)
