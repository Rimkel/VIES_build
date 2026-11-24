from pathlib import Path
from copy import deepcopy
import json
import os
import signal
import time
import cv2
import numpy as np
import pytest
import yaml
from vies.backend.config import Config
from vies.backend.contracts import JobRequest,Step,OutputSpec
from vies.backend.service import BackendService,TERMINAL,atomic_json
from vies.backend.media import inspect_media

ADAPTER='''
from pathlib import Path
from dataclasses import replace
from fractions import Fraction
import cv2,os,subprocess,sys,time

def run(seq,out,paths,params,ctx,method_id=None,**kw):
    if method_id=='fail':raise ValueError('expected test failure')
    if method_id=='slow':
        if params['child_pid']:
            child=subprocess.Popen([sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])
            Path(params['child_pid']).write_text(str(child.pid))
        time.sleep(params['delay'])
    files=sorted(seq.path.glob('*.png'));index=0
    for i,file in enumerate(files):
        im=cv2.imread(str(file));im=(im*params['gain']).clip(0,255).astype('uint8')
        if method_id=='upscale':im=cv2.resize(im,(seq.width*2,seq.height*2))
        repeat=2 if method_id=='double' and i<len(files)-1 else 1
        for _ in range(repeat):
            cv2.imwrite(str(out/f'{index:08d}.png'),im);index+=1
    return replace(seq,path=out,count=index,fps=str(Fraction(seq.fps)*2) if method_id=='double' else seq.fps,
                   width=seq.width*2 if method_id=='upscale' else seq.width,height=seq.height*2 if method_id=='upscale' else seq.height)
'''

@pytest.fixture
def queue_env(tmp_path,monkeypatch):
    original=Config();data=deepcopy(original.data)
    data['project_root']=str(tmp_path)
    data['runtime'].update(cache_dir='.runtime/jobs',outputs_dir='outputs',device='cpu')
    data['media']['ffmpeg']=str(original.resolve(data['media']['ffmpeg']))
    data['media']['ffprobe']=str(original.resolve(data['media']['ffprobe']))
    params={'gain':{'type':'float','default':1.,'min':0.,'max':2.},
            'delay':{'type':'float','default':0.,'min':0.,'max':60.},'child_pid':{'type':'path','default':''}}
    data['methods']={name:{'name':name,'category':'测试','adapter':'queue_fixture:run','params':deepcopy(params)}
                     for name in ('copy','double','upscale','slow','fail','masked')}
    data['methods']['masked']['requires_mask']=True
    data['methods']['double']['changes_timing']=True
    data['methods']['upscale']['changes_geometry']=True
    config_path=tmp_path/'app.yaml';config_path.write_text(yaml.safe_dump(data))
    (tmp_path/'queue_fixture.py').write_text(ADAPTER)
    monkeypatch.setenv('PYTHONPATH',str(tmp_path)+os.pathsep+os.environ.get('PYTHONPATH',''))
    frames=tmp_path/'素材 帧';frames.mkdir()
    for i in range(5):cv2.imwrite(str(frames/f'{i:08d}.png'),np.full((32,48,3),40+i*10,np.uint8))
    events=[];service=BackendService(Config(config_path),events.append)
    yield service,frames,events,config_path,data
    service.close(cancel=True)
    assert service.wait_closed(12)


def wait_for(predicate,timeout=30):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.05)
    raise AssertionError('Timed out waiting for worker')


def wait_job(service,job):
    wait_for(lambda:service.jobs[job]['status'] in TERMINAL)
    record=service.jobs[job]
    if record['status']=='failed':print((Path(record['directory'])/'model.log').read_text())
    return record


def test_multistep_plugin_and_snapshot(queue_env):
    service,frames,events,path,data=queue_env
    blocker=service.submit_job(JobRequest(str(frames),[Step('slow',{'delay':.3})],OutputSpec(format='png'),device='cpu'))
    params={'gain':1.}
    request=JobRequest(str(frames),[Step('copy',params),Step('double'),Step('upscale')],OutputSpec(format='mp4'),fps='25',device='cpu')
    job=service.submit_job(request)
    params['gain']=0.;request.steps[1].enabled=False
    data['methods']['copy']['params']['gain']['default']=0.
    path.write_text(yaml.safe_dump(data))
    result=wait_job(service,job)
    assert result['status']=='completed'
    assert result['request']['steps'][0]['params']['gain']==1.
    assert result['media']['frame_count']==10 and result['media']['fps']=='50'
    assert (result['media']['width'],result['media']['height'])==(96,64)
    assert abs(result['media']['duration']-.2)<.001
    sequence=Path(result['sequence'])
    assert len(list(sequence.glob('*.png')))==9
    assert cv2.imread(str(sequence/'00000000.png')).mean()>35
    kinds=[event.type for event in events if event.job_id==job]
    assert kinds[0]=='queued' and kinds[-1]=='completed'


def test_failure_does_not_stop_queue_and_retry(queue_env):
    service,frames,*_=queue_env
    failed=service.submit_job(JobRequest(str(frames),[Step('fail')],OutputSpec(format='png'),device='cpu'))
    succeeded=service.submit_job(JobRequest(str(frames),[],OutputSpec(format='png'),device='cpu'))
    assert wait_job(service,failed)['status']=='failed'
    assert wait_job(service,succeeded)['status']=='completed'
    retried=service.retry_job(succeeded)
    result=wait_job(service,retried)
    assert result['status']=='completed'
    assert result['output']!=service.jobs[succeeded]['output']


def process_running(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def test_cancel_pending_and_owned_descendant(queue_env):
    service,frames,_,config_path,_=queue_env
    pid_file=config_path.parent/'child.pid'
    running=service.submit_job(JobRequest(str(frames),[Step('slow',{'delay':30.,'child_pid':str(pid_file)})],OutputSpec(format='png'),device='cpu'))
    queued=service.submit_job(JobRequest(str(frames),[],OutputSpec(format='png'),device='cpu'))
    service.cancel_job(queued)
    wait_for(pid_file.exists)
    child=int(pid_file.read_text());assert process_running(child)
    time.sleep(.2)  # Let the child install its TERM handler.
    service.cancel_job(running)
    wait_for(lambda:not process_running(child),timeout=9)
    wait_for(lambda:service._process is None,timeout=9)
    assert service.jobs[running]['status']=='cancelled'
    assert service.jobs[queued]['status']=='cancelled'
    assert not Path(service.jobs[queued]['output']).exists()
    after=service.submit_job(JobRequest(str(frames),[],OutputSpec(format='png'),device='cpu'))
    assert wait_job(service,after)['status']=='completed'


def test_mask_snapshot_and_binding(queue_env):
    service,frames,_,config_path,_=queue_env
    masks=config_path.parent/'masks';masks.mkdir()
    for i in range(5):cv2.imwrite(str(masks/f'{i:08d}.png'),np.ones((32,48),np.uint8))
    (masks/'mask.json').write_text(json.dumps({'source':str(frames),'width':48,'height':32,'count':5,'fps':'25'}))
    job=service.submit_job(JobRequest(str(frames),[Step('masked',mask_path=str(masks)),Step('masked',mask_path=str(masks))],OutputSpec(format='png'),device='cpu'))
    record=service.jobs[job]
    copied=[Path(step['mask_path']) for step in record['request']['steps']]
    assert copied[0]!=copied[1]
    cv2.imwrite(str(masks/'00000000.png'),np.zeros((32,48),np.uint8))
    assert cv2.imread(str(copied[0]/'00000000.png'),0).max()==1
    assert wait_job(service,job)['status']=='completed'
    bad=json.loads((masks/'mask.json').read_text());bad['source']=str(config_path.parent/'different-video.mp4')
    (masks/'mask.json').write_text(json.dumps(bad))
    job=service.submit_job(JobRequest(str(frames),[Step('masked',mask_path=str(masks))],OutputSpec(format='png'),device='cpu'))
    result=wait_job(service,job)
    assert result['status']=='failed' and '另一份素材' in result['error']


def test_recovery_and_output_validation(queue_env):
    service,frames,_,config_path,_=queue_env
    directory=service.config.runtime_dir/'old-crashed';directory.mkdir()
    state={'id':'old-crashed','status':'processing','source':str(frames),'output':'unused','directory':str(directory)}
    atomic_json(directory/'state.json',state)
    recovered=BackendService(Config(config_path))
    assert recovered.jobs['old-crashed']['status']=='interrupted'
    recovered.close();recovered.wait_closed(2)
    with pytest.raises(ValueError,match='.mp4'):
        service.submit_job(JobRequest(str(frames),[],OutputSpec(str(config_path.parent/'wrong.avi')),device='cpu'))
    before=set(service.config.runtime_dir.iterdir())
    with pytest.raises(FileExistsError):
        service.submit_job(JobRequest(str(frames),[],OutputSpec(str(config_path),format='png'),device='cpu'))
    assert set(service.config.runtime_dir.iterdir())==before
    job=service.submit_job(JobRequest(str(frames),[],OutputSpec(str(config_path.parent/'no-suffix')),device='cpu'))
    assert wait_job(service,job)['output'].endswith('no-suffix.mp4')


def test_cuda_only_methods_reject_cpu_before_job_creation(queue_env):
    from vies.backend.worker import execute
    service,frames,_,config_path,data=queue_env
    service.config.methods['copy']['requires_cuda']=True
    data['methods']['copy']['requires_cuda']=True
    config_path.write_text(yaml.safe_dump(data))
    request=JobRequest(str(frames),[Step('copy')],OutputSpec(format='png'),device='cpu')
    before=set(service.config.runtime_dir.iterdir())
    with pytest.raises(ValueError,match='需要 CUDA 显卡'):
        service.submit_job(request)
    assert set(service.config.runtime_dir.iterdir())==before
    request.config_path=str(config_path)
    with pytest.raises(ValueError,match='需要 CUDA 显卡'):
        execute(request,config_path.parent/'unused',lambda *args,**kwargs:None)
    request.steps[0].enabled=False
    job=service.submit_job(request)
    assert wait_job(service,job)['status']=='completed'


def test_device_defaults_to_config_and_explicit_device_wins(queue_env):
    service,frames,_,config_path,_=queue_env
    service.config.data['runtime']['device']='cuda:7'
    # No model steps: this tests the device snapshot without requiring a GPU.
    default_request=JobRequest(str(frames),[],OutputSpec(format='png'))
    assert default_request.device is None
    inherited=service.submit_job(default_request)
    service.config.data['runtime']['device']='cuda:9'
    explicit=service.submit_job(JobRequest(str(frames),[],OutputSpec(format='png'),device='cpu'))
    assert wait_job(service,inherited)['request']['device']=='cuda:7'
    assert wait_job(service,explicit)['request']['device']=='cpu'
    assert service.jobs[inherited]['status']==service.jobs[explicit]['status']=='completed'

    # Direct worker entry also accepts an omitted device in a request JSON.
    import subprocess,sys
    direct=deepcopy(service.jobs[inherited]['request']);direct['device']=None
    direct_dir=config_path.parent/'direct-worker';direct_dir.mkdir()
    direct['output']['path']=str(config_path.parent/'direct-output')
    request_file=direct_dir/'request.json';request_file.write_text(json.dumps(direct))
    result=subprocess.run([sys.executable,'-m','vies.backend.worker',str(request_file)],
                          capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    assert any(json.loads(line)['type']=='completed' for line in result.stdout.splitlines())
