"""Real codecs/containers, frame counts, audio and export round trips."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import json
import subprocess
import cv2
import numpy as np
import pytest

from vies.backend.config import Config
from vies.backend.contracts import OutputSpec
from vies.backend.media import inspect_media, decode_media, export_sequence, validate_sequence, run_ffmpeg, binary


@pytest.fixture(scope='module')
def samples(tmp_path_factory):
    root = tmp_path_factory.mktemp('媒体 空格')
    cfg = Config()
    video = root / '输入 声音 29.97.mp4'
    run_ffmpeg(['-f','lavfi','-i','testsrc2=size=160x96:rate=30000/1001',
                '-f','lavfi','-i','sine=frequency=440:sample_rate=48000',
                '-t','1.2012','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac',video],cfg)
    rotated = root / '旋转.mp4'
    run_ffmpeg(['-display_rotation:v:0','90','-i',video,'-c','copy',rotated],cfg)
    vfr = root / '可变帧率.mkv'
    run_ffmpeg(['-f','lavfi','-i','testsrc2=size=160x96:rate=30',
                '-f','lavfi','-i','sine=frequency=660:sample_rate=48000',
                '-t','1.5','-vf',"select='if(lt(t,0.75),not(mod(n,3)),1)'",'-fps_mode','vfr',
                '-c:v','libx264','-c:a','pcm_s16le',vfr],cfg)
    hd = root / '720p.mp4'
    run_ffmpeg(['-f','lavfi','-i','testsrc2=size=1280x720:rate=25','-t','0.24',
                '-c:v','libx264','-pix_fmt','yuv420p',hd],cfg)
    odd = root / '序列 奇数'
    odd.mkdir()
    for i in range(5):
        image = np.zeros((35,51,3),np.uint8)
        image[:,:,i%3] = 40+i*30
        cv2.imwrite(str(odd / f'帧 {i}.png'),image)
    return root,cfg,video,rotated,vfr,hd,odd


def decoded_audio(path,cfg):
    result=subprocess.run([binary('ffmpeg',cfg),'-v','error','-i',str(path),'-map','0:a:0',
                           '-f','f32le','-ar','48000','-ac','1','-'],capture_output=True,check=True)
    return np.frombuffer(result.stdout,dtype=np.float32)


def test_audio_fractional_fps_and_complete_decode(samples):
    root,cfg,video,*_=samples
    info=inspect_media(video,config=cfg,count_frames=True)
    assert info.fps=='30000/1001' and info.has_audio and info.frame_count_exact
    sequence=decode_media(info,root/'decoded 音频',cfg)
    assert sequence.count==info.frame_count==36
    output=export_sequence(sequence,OutputSpec(str(root/'roundtrip.mp4')),cfg)
    assert output.frame_count==36 and output.fps==info.fps and output.has_audio
    assert abs(output.duration-info.duration)<1/info.rate
    before=decoded_audio(video,cfg);after=decoded_audio(output.path,cfg)
    n=min(len(before),len(after))
    assert np.max(np.abs(before[:n]-after[:n]))<1e-6  # Compatible AAC is copied, not re-encoded.
    assert abs(len(after)-len(before))/48000<.1


def test_rotation_normalizes_geometry(samples):
    root,cfg,_,rotated,*_=samples
    info=inspect_media(rotated,config=cfg)
    assert (info.width,info.height)==(96,160) and abs(info.rotation)==90
    seq=decode_media(info,root/'decoded rotation',cfg)
    assert (seq.width,seq.height)==(96,160)
    result=export_sequence(seq,OutputSpec(str(root/'rotation output.mp4')),cfg)
    assert (result.width,result.height)==(96,160) and result.rotation==0


def test_vfr_and_non_mp4_audio_transcode(samples):
    root,cfg,_,_,vfr,*_=samples
    info=inspect_media(vfr,config=cfg)
    seq=decode_media(info,root/'decoded vfr',cfg)
    result=export_sequence(seq,OutputSpec(str(root/'vfr output.mp4')),cfg)
    assert result.has_audio and result.audio_codec=='aac'
    assert abs(result.duration-info.duration)<=max(.1,1/info.rate)
    assert result.frame_count==round(result.duration*result.rate)
    audio=decoded_audio(result.path,cfg)
    assert np.std(audio)>.01 and abs(len(audio)/48000-info.duration)<.1


def test_interpolation_holds_last_frame_and_preserves_audio(samples):
    root,cfg,video,*_=samples
    info=inspect_media(video,config=cfg)
    seq=decode_media(info,root/'for interpolation',cfg)
    out=root/'interpolated';out.mkdir()
    files=sorted(seq.path.glob('*.png'))
    index=0
    for i,file in enumerate(files):
        repeats=2 if i<len(files)-1 else 1
        for _ in range(repeats):
            (out/f'{index:08d}.png').hardlink_to(file);index+=1
    seq=replace(seq,path=out,fps=str(Fraction(seq.fps)*2),count=index)
    assert seq.count==71
    result=export_sequence(seq,OutputSpec(str(root/'interpolated.mp4')),cfg)
    assert result.frame_count==72 and result.has_audio and result.fps=='60000/1001'
    assert abs(result.duration-info.duration)<.001
    exported=export_sequence(seq,OutputSpec(str(root/'interpolated-images'),format='png'),cfg)
    assert exported.frame_count==71 and exported.duration==info.duration and exported.has_audio
    reimport=decode_media(exported,root/'reimported images',cfg)
    assert reimport.duration==info.duration and reimport.audio_source==str(video)


def test_sequence_fps_metadata_and_no_audio(samples):
    root,cfg,*_,odd=samples
    info=inspect_media(odd,'12',cfg)
    seq=decode_media(info,root/'decoded odd',cfg)
    result=export_sequence(seq,OutputSpec(str(root/'odd.mp4'),keep_audio=False),cfg)
    assert (result.width,result.height)==(52,36)
    assert result.frame_count==5 and not result.has_audio
    output=export_sequence(seq,OutputSpec(str(root/'images out'),format='png',keep_audio=False),cfg)
    assert output.fps=='12' and output.frame_count==5
    assert inspect_media(output.path,'24',cfg).duration==5/24


def test_16bit_roundtrip_and_sdr_preview(samples):
    root,cfg,*_=samples
    source=root/'sixteen';source.mkdir()
    for i in range(3):
        image=np.full((32,48,3),10000+i*15000,np.uint16)
        cv2.imwrite(str(source/f'{i:08d}.png'),image)
    info=inspect_media(source,'25',cfg)
    assert info.bit_depth==16
    seq=decode_media(info,root/'decoded sixteen',cfg)
    assert seq.bit_depth==16
    output=export_sequence(seq,OutputSpec(str(root/'sixteen tif'),format='tiff'),cfg)
    assert output.bit_depth==16
    for first,second in zip(sorted(source.glob('*.png')),sorted(Path(output.path).glob('*.tiff'))):
        assert np.array_equal(cv2.imread(str(first),-1),cv2.imread(str(second),-1))
    preview=export_sequence(seq,OutputSpec(str(root/'sixteen preview.mp4')),cfg)
    assert preview.frame_count==3 and preview.width==48


def test_720p_and_no_overwrite(samples):
    root,cfg,_,_,_,hd,_=samples
    info=inspect_media(hd,config=cfg)
    seq=decode_media(info,root/'decoded720',cfg)
    result=export_sequence(seq,OutputSpec(str(root/'720 output.mp4')),cfg)
    assert (result.width,result.height,result.frame_count)==(1280,720,6)
    original=Path(result.path).read_bytes()
    with pytest.raises(FileExistsError):export_sequence(seq,OutputSpec(result.path),cfg)
    assert Path(result.path).read_bytes()==original


def test_broken_video_and_inconsistent_images(samples):
    root,cfg,*_=samples
    broken=root/'坏视频.mp4';broken.write_bytes(b'not a video')
    with pytest.raises(ValueError,match='无法读取视频'):inspect_media(broken,config=cfg)
    damaged=root/'damaged sequence';damaged.mkdir()
    cv2.imwrite(str(damaged/'0.png'),np.zeros((32,48,3),np.uint8))
    (damaged/'1.png').write_bytes(b'broken')
    info=inspect_media(damaged,config=cfg)
    with pytest.raises(ValueError,match='图片损坏'):decode_media(info,root/'failed decoded',cfg)


def test_export_accepts_noncanonical_adapter_names(samples):
    root,cfg,*_,odd=samples
    seq=decode_media(inspect_media(odd,'25',cfg),root/'noncanonical',cfg)
    for i,file in enumerate(sorted(seq.path.glob('*.png'))):file.rename(seq.path/f'frame-{i+1:03d}.png')
    result=export_sequence(seq,OutputSpec(str(root/'noncanonical.mp4')),cfg)
    assert result.frame_count==5


def test_legacy_avi_uses_actual_decode_count(tmp_path):
    cfg=Config();source=cfg.root/'data/稳相/video/sample.avi'
    if not source.exists():pytest.skip('Optional original AVI fixture not present')
    quick=inspect_media(source,config=cfg)
    actual=inspect_media(source,config=cfg,count_frames=True)
    assert quick.frame_count==449 and actual.frame_count==447
    seq=decode_media(actual,tmp_path/'avi frames',cfg)
    # CFR normalization may repeat frames across timestamp gaps; it must never
    # truncate to a brittle OpenCV/container header loop bound.
    assert seq.count>=actual.frame_count
    output=export_sequence(seq,OutputSpec(str(tmp_path/'avi roundtrip.mp4')),cfg)
    assert abs(output.duration-actual.duration)<=1/actual.rate+.001
    assert output.frame_count==round(actual.duration*actual.rate)


def test_delayed_audio_keeps_offset(tmp_path):
    cfg=Config();source=tmp_path/'delayed.mp4'
    run_ffmpeg(['-f','lavfi','-i','testsrc2=size=160x96:rate=25',
                '-itsoffset','0.25','-f','lavfi','-i','sine=frequency=880:sample_rate=48000',
                '-t','1.2','-c:v','libx264','-c:a','aac',source],cfg)
    info=inspect_media(source,config=cfg)
    assert info.audio_start-info.start_time>.2
    seq=decode_media(info,tmp_path/'delayed frames',cfg)
    output=export_sequence(seq,OutputSpec(str(tmp_path/'delayed output.mp4')),cfg)
    samples=decoded_audio(output.path,cfg)
    assert np.max(np.abs(samples[:4800]))<.001
    assert np.std(samples[24000:30000])>.02
    assert abs(len(samples)/48000-info.duration)<.1


def test_vfr_detected_from_pts_when_header_rates_match(samples):
    root,cfg,video,_,vfr,*_=samples
    probe=subprocess.run([binary('ffprobe',cfg),'-v','error','-select_streams','v:0',
                          '-show_entries','stream=avg_frame_rate,r_frame_rate','-of','json',str(vfr)],
                         capture_output=True,text=True,check=True)
    stream=json.loads(probe.stdout)['streams'][0]
    assert stream['avg_frame_rate']==stream['r_frame_rate']=='30/1'
    quick=inspect_media(vfr,config=cfg)
    exact=inspect_media(vfr,config=cfg,count_frames=True)
    assert quick.vfr and exact.vfr and exact.frame_count==30
    assert not inspect_media(video,config=cfg).vfr
    # A 30 fps MKV uses millisecond PTS, so its 33/34 ms intervals are CFR.
    cfr_mkv=root/'cfr quantized.mkv'
    run_ffmpeg(['-f','lavfi','-i','testsrc2=size=160x96:rate=30','-t','1.0',
                '-c:v','libx264',cfr_mkv],cfg)
    assert not inspect_media(cfr_mkv,config=cfg).vfr
    legacy=cfg.root/'data/稳相/video/sample.avi'
    if legacy.exists():
        assert not inspect_media(legacy,config=cfg,count_frames=True).vfr
