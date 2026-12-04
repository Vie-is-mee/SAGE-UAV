"""Ensure approved B1 COCO is usable by the existing Kaggle GFL runner."""
import json
import pytest
from scripts.tv2_prepare_training_set import prepare_training_set


def setup(tmp):
    b1=tmp/'b1';b1.mkdir()
    src=tmp/'source_images';src.mkdir()
    (src/'SYN_001.jpg').write_bytes(b'mock')
    coco={'images':[{'id':1,'file_name':'SYN_001.jpg'}],
          'annotations':[{'id':1,'image_id':1,'category_id':4,'bbox':[1,1,10,10]}],
          'categories':[{'id':4,'name':'car'}]}
    (b1/'pseudo_coco.json').write_text(json.dumps(coco))
    (b1/'manifest.json').write_text(json.dumps({'real_image_ids':['11'],
                        'synthetic':[{'image_id':'1'}],'rejected':[]}))
    return b1,src


def test_package_b1_into_kaggle_synthetic_dataset(tmp_path):
    b1,src=setup(tmp_path)
    out=tmp_path/'syn'/'B2'
    result=prepare_training_set(b1,src,out)
    assert result['images']==1 and result['annotations']==1
    assert (out/'images').is_symlink()
    assert (out/'images'/'SYN_001.jpg').read_bytes()==b'mock'
    assert json.loads((out/'instances.json').read_text())['images'][0]['id']==1
    with pytest.raises(FileExistsError):
        prepare_training_set(b1,src,out)


def test_review_images_never_sneak_into_gfl(tmp_path):
    b1,src=setup(tmp_path)
    (b1/'manifest.json').write_text(json.dumps({'real_image_ids':['11'],
                        'synthetic':[],'rejected':[{'image_id':'1'}]}))
    with pytest.raises(ValueError,match='approved manifest'):
        prepare_training_set(b1,src,tmp_path/'out')


def test_missing_source_image_refused(tmp_path):
    b1,src=setup(tmp_path)
    (src/'SYN_001.jpg').unlink()
    with pytest.raises(FileNotFoundError,match='synthetic image missing'):
        prepare_training_set(b1,src,tmp_path/'out')
