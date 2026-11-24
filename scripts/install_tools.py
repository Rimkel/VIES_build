#!/usr/bin/env python3
"""Install the pinned Linux x86-64 FFmpeg/ffprobe pair into this project only.

The build is listed by ffmpeg.org/download.html. The archive's SHA-256 is
recorded by its publisher's GitHub release; no shell or system package changes
are used. Existing matching binaries are left in place.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'n8.1.3-41-ga8029b6528-20261124'
URL = ('https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/'
       'autobuild-2026-11-24-12-41/ffmpeg-n8.1.3-41-ga8029b6528-linux64-gpl-8.1.tar.xz')
SHA256 = 'b4234c329574dd1d821ab79999f9e5e727045bf24d11847e1e14deba27cea5a8'


def matches(destination):
    try:
        return all(VERSION in subprocess.check_output([str(destination / 'bin' / tool), '-version'], text=True).splitlines()[0]
                   for tool in ('ffmpeg', 'ffprobe'))
    except (OSError, subprocess.CalledProcessError, IndexError):
        return False


def main():
    parser = argparse.ArgumentParser(description='安装项目专用 FFmpeg/ffprobe')
    parser.add_argument('--archive', type=Path, help='使用已下载的固定版本 tar.xz')
    parser.add_argument('--force', action='store_true', help='重新安装同一固定版本')
    args = parser.parse_args()
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
        raise SystemExit('该安装包仅适用于 Linux x86-64；其他平台请在 app.yaml 配置一对兼容工具。')
    destination = ROOT / 'tools' / 'ffmpeg'
    if not args.force and matches(destination):
        print(f'已安装匹配的 FFmpeg/ffprobe：{VERSION}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ffmpeg-install-', dir=destination.parent) as temporary:
        work = Path(temporary)
        archive = args.archive or work / 'ffmpeg.tar.xz'
        if not args.archive:
            print('下载固定版本 FFmpeg/ffprobe…', flush=True)
            request = urllib.request.Request(URL, headers={'User-Agent': 'VIES installer'})
            with urllib.request.urlopen(request, timeout=90) as response, archive.open('wb') as target:
                shutil.copyfileobj(response, target, length=1024 * 1024)
        digest = hashlib.sha256()
        with archive.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise SystemExit('下载文件校验失败；未更改现有工具。请确认使用上述固定版本发布文件。')
        stage = work / 'install'
        (stage / 'bin').mkdir(parents=True)
        found = set()
        with tarfile.open(archive, 'r:xz') as bundle:
            for entry in bundle:
                if not entry.isfile():
                    continue
                name = Path(entry.name).name
                if name in ('ffmpeg', 'ffprobe') and '/bin/' in entry.name:
                    target = stage / 'bin' / name
                    found.add(name)
                elif name.upper().startswith(('LICENSE', 'COPYING')):
                    target = stage / name
                else:
                    continue
                source = bundle.extractfile(entry)
                with source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
                if name in found:
                    target.chmod(0o755)
        if found != {'ffmpeg', 'ffprobe'} or not matches(stage):
            raise SystemExit('安装包没有包含匹配的 FFmpeg/ffprobe，未更改现有工具。')
        destination.mkdir(exist_ok=True)
        (destination / 'bin').mkdir(exist_ok=True)
        for file in stage.rglob('*'):
            if file.is_file():
                target = destination / file.relative_to(stage)
                file.replace(target)
        (destination / 'source.json').write_text(json.dumps({
            'url': URL, 'sha256': SHA256, 'version': VERSION,
            'source': 'https://ffmpeg.org/download.html',
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'安装完成：{destination}')


if __name__ == '__main__':
    main()
