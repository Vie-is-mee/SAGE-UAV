import json
from pathlib import Path
import pytest
from scripts.sage_pipeline import command, verify_assets, sha256
from kaggle import runner

def test_pipeline_protocol(tmp_path):
    ck=tmp_path/'model.pth'; ck.write_bytes(b'toy')
    c=command('evaluate',['--models',f'example={ck}'])
    assert c[c.index('--infer-keep')+1]=='3000'
    with pytest.raises(ValueError): command('evaluate',['--models','x=*.pth'])
    with pytest.raises(ValueError): command('evaluate',['--models',f'x={ck}','--infer-keep','100'])

def test_asset_hash(tmp_path):
    p=tmp_path/'x'; p.write_bytes(b'abc')
    verify_assets([{'path':str(p),'sha256':sha256(p)}])
    with pytest.raises(ValueError): verify_assets([{'path':str(p),'sha256':'0'*64}])

def test_explicit_and_ambiguous_input(tmp_path,monkeypatch):
    ip=tmp_path/'input'; w=tmp_path/'work'; sc=tmp_path/'scratch'
    for p in (ip,w,sc): p.mkdir()
    for d in ('a','b'):
        (ip/d).mkdir(); (ip/d/'model.pth').write_bytes(b'x')
    monkeypatch.setattr(runner,'INPUT',str(ip))
    monkeypatch.setattr(runner,'WORK',w); monkeypatch.setattr(runner,'SCRATCH',sc)
    monkeypatch.setenv('SAGE_STRICT_INPUTS','1')
    with pytest.raises(ValueError): runner.find_input_file('model.pth')
    assert runner.find_input_file(str(ip/'a'/'model.pth')) == ip/'a'/'model.pth'

def test_explicit_ann_dir(tmp_path,monkeypatch):
    monkeypatch.setenv('SAGE_ANN_DIR',str(tmp_path))
    with pytest.raises(FileNotFoundError): runner.find_ann_dir()
    (tmp_path/'instances_train_fit.json').write_text('{}')
    assert runner.find_ann_dir()==tmp_path
