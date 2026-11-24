"""Qt-free media IO with explicit frame rates, timing and audio preservation."""

from pathlib import Path
from fractions import Fraction
from dataclasses import replace
import ctypes
import errno
import json
from itertools import islice
from statistics import median
import math
import os
import shutil
import subprocess
import uuid

from .config import Config
from .contracts import MediaInfo, FrameSequence
from vies.methods.common import image_paths

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".flv",
    ".webm",
    ".m4v",
    ".mpeg",
    ".mpg",
    ".mts",
    ".m2ts",
}


def binary(name, config=None):
    cfg = config or Config()
    path = cfg.resolve(cfg.data["media"][name])
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {name}：{path}，请运行 scripts/install_tools.py")
    return str(path)


def run_ffmpeg(args, config=None):
    result = subprocess.run(
        [
            binary("ffmpeg", config),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            *map(str, args),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError("FFmpeg：" + result.stderr.strip()[-5000:])
    return result


def _fraction(value, fallback="25"):
    try:
        rate = Fraction(value)
        return str(rate) if 0 < float(rate) <= 1000 else fallback
    except (ValueError, ZeroDivisionError, TypeError, OverflowError):
        return fallback


def _number(value, fallback=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else fallback
    except (ValueError, TypeError):
        return fallback


def _sequence_metadata(path):
    file = path / "sequence.json"
    if not file.exists():
        return {}
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        raise ValueError(f"图像序列的 sequence.json 已损坏：{path}")


def _variable_frame_intervals(timestamps, time_base, rate):
    """Detect VFR from a bounded PTS sample without decoding the full video.

    Quantized Matroska timestamps can alternate 33/34 ms for ordinary 30 fps.
    Broken legacy AVI timestamps may arrive out of presentation order; those
    are unsuitable evidence and must not turn a frame-header error into VFR.
    """
    if len(timestamps) < 4 or any(value is None for value in timestamps):
        return False
    intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
    if any(interval <= 0 for interval in intervals):
        return False
    tick = float(time_base or 0)
    nominal = 1 / float(Fraction(rate))
    ticks_per_frame = nominal / tick if tick else 0
    integral_ticks = abs(ticks_per_frame - round(ticks_per_frame)) < 1e-6
    tolerance = max(
        tick * (0.5 if integral_ticks else 2), median(intervals) * .01, 1e-6
    )
    return max(intervals) - min(intervals) > tolerance


def inspect_media(path, fps=None, config=None, count_frames=False):
    """Inspect without relying on frame-count headers for completed exports.

    ``fps=None`` honors a sequence's own metadata; a supplied fps overrides it.
    Quick video inspection reports an estimated count explicitly. Processing
    reports the actual number of normalized frames after complete decoding.
    """
    cfg = config or Config()
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"找不到素材：{path}")
    if path.is_dir():
        import cv2

        files = image_paths(path)
        first = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
        if first is None:
            raise ValueError(f"无法读取图片：{files[0].name}")
        metadata = _sequence_metadata(path)
        rate = _fraction(
            (
                fps
                if fps is not None
                else metadata.get("fps", cfg.data["media"].get("sequence_fps", "25"))
            ),
            "",
        )
        if not rate:
            raise ValueError("图像序列的帧率必须大于 0 且不超过 1000")
        duration = len(files) / float(Fraction(rate))
        # Interpolation holds the last frame through the original endpoint.
        if fps is None or _fraction(metadata.get("fps"), "") == rate:
            duration = _number(metadata.get("duration"), duration)
        audio = metadata.get("audio_source")
        warnings = []
        if audio:
            audio_path = Path(audio).expanduser()
            audio_path = audio_path if audio_path.is_absolute() else path / audio_path
            audio = str(audio_path.resolve())
            if not audio_path.is_file():
                warnings.append("原音轨来源已不存在，导出时将无法保留声音")
                audio = None
        if duration <= 0:
            raise ValueError("图像序列时长必须大于 0")
        if count_frames:
            for file in files[1:]:
                image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise ValueError(f"图片损坏：{file.name}")
                if image.shape != first.shape or image.dtype != first.dtype:
                    raise ValueError(f"图像序列尺寸或位深度不一致：{file.name}")
        return MediaInfo(
            str(path),
            "sequence",
            first.shape[1],
            first.shape[0],
            rate,
            duration,
            len(files),
            has_audio=bool(audio),
            warnings=warnings,
            bit_depth=16 if first.dtype.name == "uint16" else 8,
            audio_source=audio,
            frame_count_exact=True,
        )
    args = [
        binary("ffprobe", cfg),
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
    ]
    if count_frames:
        args.append("-count_frames")
    result = subprocess.run([*args, str(path)], capture_output=True, text=True)
    if result.returncode or (count_frames and result.stderr.strip()):
        raise ValueError("无法读取视频：" + result.stderr.strip()[-2000:])
    data = json.loads(result.stdout)
    videos = [
        stream
        for stream in data.get("streams", [])
        if stream["codec_type"] == "video"
        and not stream.get("disposition", {}).get("attached_pic")
    ]
    if not videos:
        raise ValueError("素材不包含可读取的视频轨道")
    video = videos[0]
    audios = [stream for stream in data["streams"] if stream["codec_type"] == "audio"]
    audio = audios[0] if audios else {}
    rate = _fraction(video.get("avg_frame_rate"), _fraction(video.get("r_frame_rate")))
    duration = _number(
        video.get("duration"), _number(data.get("format", {}).get("duration"))
    )
    start = _number(video.get("start_time"))
    # Reject a valid header containing no decodable video; also handles formats
    # whose headers omit duration. PyAV is used here only, never Qt Multimedia.
    import av

    sampled_vfr = False
    try:
        with av.open(str(path)) as container:
            stream = next(
                stream
                for stream in container.streams.video
                if stream.index == video["index"]
            )
            decoded = container.decode(stream)
            first_frame = next(decoded, None)
            if first_frame is None:
                raise ValueError("视频没有可解码的画面")
            # At most 24 frames are decoded during normal import. Header
            # avg/r_frame_rate fields alone miss VFR streams in Matroska.
            sampled_times = [first_frame.time]
            sampled_times.extend(frame.time for frame in islice(decoded, 23))
            sampled_vfr = _variable_frame_intervals(
                sampled_times, stream.time_base, rate
            )
            if duration <= 0:
                first_time = float(first_frame.time or 0)
                last_time = max(
                    (value for value in sampled_times if value is not None),
                    default=first_time,
                )
                for frame in decoded:
                    last_time = max(last_time, float(frame.time or last_time))
                duration = last_time - first_time + 1 / float(Fraction(rate))
    except (av.AVError, StopIteration) as exc:
        raise ValueError(f"无法解码视频：{exc}") from exc
    rotation = int(_number(video.get("tags", {}).get("rotate")))
    for side in video.get("side_data_list", []):
        if "rotation" in side:
            rotation = int(side["rotation"])
    width, height = video["width"], video["height"]
    if abs(rotation) % 180 == 90:
        width, height = height, width
    raw_count = video.get("nb_read_frames" if count_frames else "nb_frames", "N/A")
    if count_frames and not str(raw_count).isdigit():
        raise ValueError("无法确认视频的实际解码帧数")
    count = (
        int(raw_count)
        if str(raw_count).isdigit()
        else round(duration * float(Fraction(rate)))
    )
    if count <= 0:
        raise ValueError("视频没有有效帧")
    warnings = (
        [] if count_frames else ["导入帧数为容器估计值，处理时以实际解码结果为准"]
    )
    return MediaInfo(
        str(path),
        "video",
        width,
        height,
        rate,
        duration,
        count,
        bool(audio),
        rotation,
        sampled_vfr or _fraction(video.get("r_frame_rate")) != rate,
        audio.get("codec_name", ""),
        start,
        _number(audio.get("start_time")),
        warnings,
        bit_depth=max(8, int(_number(video.get("bits_per_raw_sample"), 8))),
        audio_source=str(path) if audio else None,
        frame_count_exact=count_frames,
        video_stream_index=video["index"],
        audio_stream_index=audio.get("index"),
    )


def decode_media(info, output, config=None, progress=None):
    """Normalize all frames into a numbered CFR sequence and preserve its audio."""
    import cv2

    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    if info.kind == "sequence":
        files = image_paths(info.path)
        depth = None
        for index, file in enumerate(files):
            image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"图片损坏：{file.name}")
            if image.shape[:2] != (info.height, info.width):
                raise ValueError(f"图像序列尺寸不一致：{file.name}")
            if depth is not None and depth != image.dtype:
                raise ValueError(f"图像序列位深度不一致：{file.name}")
            depth = image.dtype
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if not cv2.imwrite(str(out / f"{index:08d}.png"), image):
                raise OSError("写入解码缓存失败")
            if progress:
                progress(index + 1, len(files), "读取图像序列")
    else:
        run_ffmpeg(
            [
                "-xerror",
                "-i",
                info.path,
                "-map",
                f"0:{info.video_stream_index}",
                "-an",
                "-vf",
                f"setpts=PTS-STARTPTS,fps=fps={info.fps}:start_time=0:round=near",
                "-fps_mode",
                "cfr",
                "-pix_fmt",
                "rgb24",
                "-threads",
                "2",
                "-start_number",
                "0",
                out / "%08d.png",
            ],
            config,
        )
    files = image_paths(out)
    first = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
    if first is None:
        raise ValueError("解码未生成有效画面")
    return FrameSequence(
        out,
        info.fps,
        info.duration,
        first.shape[1],
        first.shape[0],
        len(files),
        info.audio_source
        or (info.path if info.kind == "video" and info.has_audio else None),
        16 if first.dtype.name == "uint16" else 8,
    )


def validate_sequence(sequence, expected=None):
    import cv2

    files = image_paths(sequence.path)
    if expected is not None and len(files) != expected:
        raise RuntimeError(f"输出帧数错误：需要 {expected}，实际 {len(files)}")
    shape = dtype = None
    for file in files:
        image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise RuntimeError(f"无法读取输出：{file.name}")
        if shape is None:
            shape, dtype = image.shape, image.dtype
        if image.shape != shape or image.dtype != dtype:
            raise RuntimeError("模型输出的画面尺寸或位深度不一致")
    return replace(
        sequence,
        count=len(files),
        height=shape[0],
        width=shape[1],
        bit_depth=16 if dtype.name == "uint16" else 8,
    )


def validate_masks(mask_path, sequence, source_path=None):
    """Validate every mask before inference, using actual normalized frame count."""
    import cv2

    folder = Path(mask_path).expanduser().resolve()
    files = image_paths(folder)
    if len(files) != sequence.count:
        raise ValueError(
            f"掩码数量 {len(files)} 与实际输入帧数 {sequence.count} 不一致"
        )
    for file in files:
        image = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (sequence.height, sequence.width):
            raise ValueError(f"掩码尺寸与素材不匹配：{file.name}")
    metadata = folder / "mask.json"
    if metadata.exists():
        data = json.loads(metadata.read_text(encoding="utf-8"))
        if (
            source_path
            and data.get("source")
            and Path(data["source"]).expanduser().resolve()
            != Path(source_path).expanduser().resolve()
        ):
            raise ValueError("此掩码属于另一份素材，请重新导入或编辑掩码")
        for key, expected in [
            ("width", sequence.width),
            ("height", sequence.height),
            ("count", sequence.count),
        ]:
            if key in data and data[key] != expected:
                raise ValueError(f"掩码元数据 {key} 与素材不匹配")
        if data.get("fps") and Fraction(data["fps"]) != Fraction(sequence.fps):
            raise ValueError("掩码帧率与当前素材不匹配，请重新生成掩码")


def _publish(stage, destination):
    """Atomic publish with no replacement, even if another process wins a race."""
    if stage.is_file():
        os.link(stage, destination)
        stage.unlink()
        return
    # This desktop is Linux; renameat2 provides no-replace directory publication.
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError("系统不支持安全发布输出目录（renameat2）")
    result = renameat2(-100, os.fsencode(stage), -100, os.fsencode(destination), 1)
    if result:
        code = ctypes.get_errno()
        if code == errno.EEXIST:
            raise FileExistsError(f"输出已存在：{destination}")
        raise OSError(code, os.strerror(code), str(destination))


def export_sequence(sequence, spec, config=None):
    """Incrementally encode frames; commit only after a full decode validation."""
    import cv2

    cfg = config or Config()
    destination = Path(spec.path).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"输出已存在：{destination}")
    if spec.format not in ("mp4", "png", "tiff"):
        raise ValueError("不支持的输出格式")
    if spec.format == "mp4" and destination.suffix.lower() != ".mp4":
        raise ValueError("MP4 视频的输出文件名必须以 .mp4 结尾")
    destination.parent.mkdir(parents=True, exist_ok=True)
    files = image_paths(sequence.path)
    if len(files) != sequence.count:
        raise ValueError("导出序列帧数与处理结果不一致")
    token = uuid.uuid4().hex[:8]
    stage = destination.with_name(
        f".{destination.stem}.{token}.partial"
        + (".mp4" if spec.format == "mp4" else "")
    )
    audio = sequence.audio_source if spec.keep_audio else None
    if spec.format in ("png", "tiff"):
        stage.mkdir()
        try:
            for index, file in enumerate(files):
                image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
                if image is None or not cv2.imwrite(
                    str(stage / f"{index:08d}.{spec.format}"), image
                ):
                    raise OSError(f"图像导出失败：{file.name}")
            metadata = {
                "fps": sequence.fps,
                "duration": sequence.duration,
                "bit_depth": sequence.bit_depth,
                "audio_source": audio,
            }
            (stage / "sequence.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            inspect_media(stage, config=cfg, count_frames=True)
            _publish(stage, destination)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        return inspect_media(destination, config=cfg)
    # Adapters normally return canonical PNGs. Normalize arbitrary valid adapter
    # output names with hard links, without duplicating image data on disk.
    canonical = all(
        file.name == f"{index:08d}{files[0].suffix}" for index, file in enumerate(files)
    )
    inputs = sequence.path
    temporary_inputs = None
    if not canonical:
        temporary_inputs = destination.parent / f".vies-encode-{token}"
        temporary_inputs.mkdir()
        inputs = temporary_inputs
        try:
            for index, file in enumerate(files):
                target = inputs / f"{index:08d}.png"
                # Also normalize mixed image formats, not just their suffixes.
                image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
                if image is None or not cv2.imwrite(str(target), image):
                    raise OSError(f"无法规范化输出帧：{file.name}")
        except BaseException:
            shutil.rmtree(temporary_inputs, ignore_errors=True)
            raise
    suffix = ".png" if temporary_inputs else files[0].suffix
    args = [
        "-framerate",
        sequence.fps,
        "-start_number",
        "0",
        "-i",
        inputs / ("%08d" + suffix),
    ]
    audio_info = inspect_media(audio, config=cfg) if audio else None
    if audio and not audio_info.has_audio:
        raise ValueError("指定的音轨来源不包含声音")
    if audio:
        args += ["-i", audio]
    args += ["-map", "0:v:0"]
    if audio:
        args += ["-map", f"1:{audio_info.audio_stream_index}"]
    filters = f"tpad=stop_mode=clone:stop_duration={sequence.duration:.9f},pad=ceil(iw/2)*2:ceil(ih/2)*2"
    args += [
        "-vf",
        filters,
        "-t",
        f"{sequence.duration:.9f}",
        "-c:v",
        "libx264",
        "-crf",
        str(spec.crf),
        "-preset",
        spec.preset,
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
    ]
    if audio:
        offset = audio_info.audio_start - audio_info.start_time
        if audio_info.audio_codec in ("aac", "mp3", "alac") and abs(offset) < 0.001:
            args += ["-c:a", "copy"]
        else:
            delay = max(0, round(offset * 1000))
            trim = max(0, -offset)
            args += [
                "-af",
                f"atrim=start={trim},asetpts=PTS-STARTPTS,adelay={delay}:all=1,apad",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
    args += ["-movflags", "+faststart", "-n", stage]
    try:
        run_ffmpeg(args, cfg)
        info = inspect_media(stage, config=cfg, count_frames=True)
        tolerance = max(0.1, 1 / float(Fraction(sequence.fps))) + 0.001
        if abs(info.duration - sequence.duration) > tolerance:
            raise RuntimeError("导出时长与素材不一致")
        expected_count = max(
            1, round(sequence.duration * float(Fraction(sequence.fps)))
        )
        if abs(info.frame_count - expected_count) > 1:
            raise RuntimeError(
                f"导出视频帧数异常：预计 {expected_count}，实际 {info.frame_count}"
            )
        if audio and not info.has_audio:
            raise RuntimeError("音轨导出失败")
        _publish(stage, destination)
        info.path = str(destination)
        info.audio_source = str(destination) if info.has_audio else None
        return info
    except BaseException:
        stage.unlink(missing_ok=True)
        raise
    finally:
        if temporary_inputs:
            shutil.rmtree(temporary_inputs, ignore_errors=True)
