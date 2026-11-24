from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
import sys
import shutil
import yaml
import pytest
from vies.backend.config import Config
from vies.backend.contracts import Step


def test_all_weights_are_configured_and_paths_are_cwd_independent(tmp_path,monkeypatch):
    cfg=Config();expected={key:cfg.paths(key) for key in cfg.methods}
    assert len(expected)==13
    monkeypatch.chdir(tmp_path)
    second=Config()
    assert {key:second.paths(key) for key in second.methods}==expected
    assert all(not Path(spec['model_path']).is_absolute() for spec in cfg.methods.values())


def test_relative_paths_survive_project_move(tmp_path):
    original=tmp_path/'original';(original/'config').mkdir(parents=True);(original/'weights').mkdir()
    (original/'weights/dummy.pth').write_bytes(b'weights')
    data={'project_root':'..','runtime':{'cache_dir':'.runtime/jobs'},'methods':{
        'dummy':{'name':'Dummy','category':'测试','adapter':'example:run','model_path':'weights/dummy.pth','params':{}}}}
    (original/'config/app.yaml').write_text(yaml.safe_dump(data))
    moved=tmp_path/'移动后';original.rename(moved)
    cfg=Config(moved/'config/app.yaml')
    assert cfg.paths('dummy')['model_path']==moved/'weights/dummy.pth'


def test_schema_types_defaults_are_strict():
    cfg=Config()
    assert cfg.params('rife',{})['rate']==2
    with pytest.raises(ValueError):cfg.params('rife',{'rate':True})
    with pytest.raises(ValueError):cfg.params('rife',{'rate':'2'})
    with pytest.raises(ValueError):cfg.params('fastdvdnet',{'noise_sigma':float('nan')})
    with pytest.raises(ValueError):cfg.params('fastdvdnet',{'noise_sigma':-1})
    with pytest.raises(ValueError):cfg.params('rife',{'invented':1})
    first=cfg.list_methods();first['rife']['params']['rate']['default']=8
    assert cfg.params('rife',{})['rate']==2


def test_pipeline_mask_order_and_hdr_final(tmp_path):
    cfg=Config()
    with pytest.raises(ValueError,match='掩码修复步骤'):
        cfg.validate_steps([Step('rife'),Step('dstt',mask_path=str(tmp_path))])
    with pytest.raises(ValueError,match='HDR'):
        cfg.validate_steps([Step('hdr'),Step('fastdvdnet')])
    cfg.validate_steps([Step('dstt',mask_path=str(tmp_path)),Step('rife'),Step('hdr')])


def test_backend_imports_no_qt_or_models():
    command='import sys; from vies.backend import service, media, config, contracts; assert not any(k.startswith(("PyQt", "torch")) for k in sys.modules)'
    result=subprocess.run([sys.executable,'-c',command],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
