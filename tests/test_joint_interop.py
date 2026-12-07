"""CPU integration contract: both schedule variants share one sampler format."""
import copy
import pytest
from src.sage_uav.mixing import build_schedule, quality_score
from src.sage_uav.interop import build_compatible_schedule


def fixture():
    fit = {'images': [{'id': i, 'file_name': f'fit{i}.jpg'} for i in range(1, 5)]}
    original = {'images': [{'id': i, 'file_name': f'syn{i}.jpg'} for i in range(1, 7)],
                'annotations': [{'image_id': i, 'bbox': [0, 0, 8*i, 8*i]} for i in range(1, 7)]}
    prov = [{'image_path': f'images/syn{i}.jpg', 'sources': [{'file_name': 'fit1.jpg'}]} for i in range(1, 7)]
    rows = [dict(image_id=str(i), origin='synthetic', source_split='train_fit', source_image_ids=[1],
                 label_quality=i/6, consistency=.7, class_balance=.8) for i in range(1, 7)]
    for row in rows:
        row['quality_proxy'] = quality_score(row)
    quality = {'real_image_ids': ['1','2','3','4'], 'synthetic': [], 'rejected': rows}
    fixed = build_schedule(quality['real_image_ids'], rows, epochs=12, steps_per_epoch=10,
                           batch_size=8, mode='fixed', fixed_ratio=.3, seed=2026)
    return fit, original, prov, quality, fixed


def samples(schedule, kind):
    return [str(s['image_id']) for step in schedule['schedule'] for s in step['samples'] if s['kind'] == kind]


def test_snscs_and_cooloff_coexist():
    fit, original, prov, quality, fixed = fixture()
    soft = build_compatible_schedule(fit, original, prov, quality, fixed)
    again = build_compatible_schedule(fit, original, prov, quality, fixed)
    cool = build_schedule(quality['real_image_ids'], quality['rejected'], epochs=12,
                          steps_per_epoch=10, batch_size=8, mode='cooloff', fixed_ratio=.12, seed=2026)
    assert soft == again
    assert len(soft['schedule']) == len(cool['schedule']) == 120
    assert all(len(s['samples']) == 8 for p in (soft, cool) for s in p['schedule'])
    assert samples(soft, 'real') == samples(fixed, 'real')
    assert len(samples(soft, 'synthetic')) == fixed['synthetic_sample_budget']
    assert set(samples(soft, 'synthetic')) == {str(i) for i in range(1, 7)}
    assert soft['policy']['max_repeats'] <= soft['policy']['cap']
    assert cool['synthetic_sample_budget'] != soft['synthetic_sample_budget']


@pytest.mark.parametrize('fault', ['foreign_source', 'wrong_quality', 'missing_image', 'bad_fixed', 'bad_budget'])
def test_interop_rejects_bad_inputs(fault):
    f, o, p, q, b = fixture()
    if fault == 'foreign_source':
        p[0]['sources'][0]['file_name'] = 'val.jpg'
    elif fault == 'wrong_quality':
        q['rejected'][0]['quality_proxy'] = 0.0
    elif fault == 'missing_image':
        q['rejected'].pop()
    elif fault == 'bad_fixed':
        b['schedule'][0]['samples'][0]['image_id'] = '999999'
    else:
        b['synthetic_sample_budget'] += 1
    with pytest.raises(ValueError):
        build_compatible_schedule(f, o, p, q, b)
