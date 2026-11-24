"""Asynchronous, bounded preview decoding. No model or CUDA imports."""

from collections import OrderedDict
from pathlib import Path
from fractions import Fraction
import threading
import math
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage
from vies.backend.media import image_paths


def rgb_image(array):
    array = np.ascontiguousarray(array, dtype=np.uint8)
    return QImage(
        array.data,
        array.shape[1],
        array.shape[0],
        array.strides[0],
        QImage.Format_RGB888,
    ).copy()


def timeline_frame_count(info):
    """Count preview ticks, independently of a video's encoded frame count.

    A VFR container may advertise 30 fps but contain only 30 frames over 1.5 s.
    Its preview still has 45 timestamp positions on a 30 fps timeline. Image
    sequences already have explicit frame identities, so keep their real count.
    """
    if info.kind == "sequence":
        return max(1, info.frame_count)
    return max(1, math.ceil(info.duration * float(Fraction(info.fps)) - 1e-6))


def timeline_index(info, seconds):
    index = max(0, int(seconds * float(Fraction(info.fps)) + 1e-5))
    return min(index, timeline_frame_count(info) - 1)


class FrameDecoder(QThread):
    ready = pyqtSignal(int, QImage, float)
    failed = pyqtSignal(int, str)

    def __init__(self, cache_mb=96, max_side=1920, parent=None):
        super().__init__(parent)
        self.limit = max(8, int(cache_mb)) * 1024 * 1024
        self.max_side = max_side
        self._condition = threading.Condition()
        self._request = None
        self._stop = False
        self._cache = OrderedDict()
        self._bytes = 0
        self._container = None
        self._path = None
        self._stream = None
        self._iterator = None
        self._frame = None
        self._time = -1
        self._files = []
        self._files_path = None
        self.start()

    def request(self, info, seconds, token):
        with self._condition:
            self._request = (info, max(0.0, float(seconds)), int(token))
            self._condition.notify()

    def shutdown(self):
        with self._condition:
            self._stop = True
            self._condition.notify()
        self.wait(3000)

    def run(self):
        try:
            while True:
                with self._condition:
                    while self._request is None and not self._stop:
                        self._condition.wait()
                    if self._stop:
                        return
                    info, seconds, token = self._request
                    self._request = None
                try:
                    index = timeline_index(info, seconds)
                    key = (info.path, info.fps, index, info.rotation)
                    if key in self._cache:
                        result, stamp = self._cache.pop(key)
                        self._cache[key] = (result, stamp)
                    else:
                        result, stamp = self._decode(info, seconds, index)
                        size = result.byteCount()
                        while self._cache and self._bytes + size > self.limit:
                            _, (old, _stamp) = self._cache.popitem(last=False)
                            self._bytes -= old.byteCount()
                        if size <= self.limit:
                            self._cache[key] = (result, stamp)
                            self._bytes += size
                    self.ready.emit(token, result, stamp)
                except Exception as exc:
                    if not self._stop:
                        self.failed.emit(token, str(exc))
        finally:
            if self._container is not None:
                self._container.close()

    def _decode(self, info, seconds, index):
        import av, cv2

        if info.kind == "sequence":
            if self._files_path != info.path:
                self._files = image_paths(info.path)
                self._files_path = info.path
            path = self._files[min(index, len(self._files) - 1)]
            data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if data is None:
                raise ValueError(f"无法预览图片：{path.name}")
            if data.dtype == np.uint16:
                data = (data.astype(np.float32) / 257).clip(0, 255).astype(np.uint8)
            if data.ndim == 2:
                data = cv2.cvtColor(data, cv2.COLOR_GRAY2RGB)
            elif data.shape[2] == 4:
                data = cv2.cvtColor(data, cv2.COLOR_BGRA2RGB)
            else:
                data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
            stamp = index / float(Fraction(info.fps))
        else:
            if self._path != info.path:
                if self._container:
                    self._container.close()
                self._container = av.open(info.path)
                self._path = info.path
                self._stream = next(
                    (
                        s
                        for s in self._container.streams.video
                        if s.index == getattr(info, "video_stream_index", 0)
                    ),
                    self._container.streams.video[0],
                )
                self._stream.thread_type = "AUTO"
                self._stream.thread_count = 2
                self._iterator = iter(self._container.decode(self._stream))
                self._frame = None
                self._time = -1
            origin = (
                float(self._stream.start_time * self._stream.time_base)
                if self._stream.start_time is not None
                else info.start_time
            )
            target = index / float(Fraction(info.fps)) + origin
            if (
                self._frame is None
                or target < self._time - 1e-5
                or target - self._time > 1.0
            ):
                self._container.seek(
                    max(0, int(target / self._stream.time_base)),
                    stream=self._stream,
                    backward=True,
                    any_frame=False,
                )
                self._iterator = iter(self._container.decode(self._stream))
                self._frame = None
                self._time = -1
            previous = self._frame
            previous_time = self._time
            if self._frame is None or self._time < target - 1e-5:
                for frame in self._iterator:
                    if self._stop:
                        raise InterruptedError("Preview decoder stopped")
                    stamp = (
                        float(frame.pts * frame.time_base)
                        if frame.pts is not None
                        else max(0, self._time) + 1 / float(Fraction(info.fps))
                    )
                    previous, previous_time = self._frame, self._time
                    self._frame = frame
                    self._time = stamp
                    if stamp >= target - 1e-5:
                        break
            frame = self._frame
            stamp = self._time
            if frame is None:
                raise ValueError("此位置没有可解码的视频帧")
            if previous is not None and self._time - target > 1e-4:
                frame = previous
                stamp = previous_time
            width, height = frame.width, frame.height
            scale = min(1.0, self.max_side / max(width, height))
            if scale < 1:
                frame = frame.reformat(
                    width=max(1, round(width * scale)),
                    height=max(1, round(height * scale)),
                )
            data = frame.to_ndarray(format="rgb24")
            if info.rotation % 360:
                data = np.rot90(data, k=round(info.rotation / 90))
            stamp = max(0, stamp - origin)
        scale = min(1.0, self.max_side / max(data.shape[:2]))
        if scale < 1:
            data = cv2.resize(
                data,
                (
                    max(1, round(data.shape[1] * scale)),
                    max(1, round(data.shape[0] * scale)),
                ),
            )
        return rgb_image(data), stamp
