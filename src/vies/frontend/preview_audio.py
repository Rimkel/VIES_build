"""Qt audio output with a PCM cache: no GStreamer codec dependencies.

FFmpeg decodes in an owned cancellable process. QFile supplies PCM incrementally
and QAudioOutput supplies the playback clock. RAM usage does not grow with length.
"""

from pathlib import Path
import hashlib, os, signal, subprocess, threading, uuid
from PyQt5.QtCore import QObject, QThread, QFile, QIODevice, QTimer, pyqtSignal
from PyQt5.QtMultimedia import QAudio, QAudioFormat, QAudioDeviceInfo, QAudioOutput
from vies.backend.media import binary, inspect_media


class _PCMDecoder(QThread):
    ready = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, source, info, config, parent=None):
        super().__init__(parent)
        self.source = source
        self.info = info
        self.config = config
        self.cancelled = False
        self.process = None
        self._lock = threading.Lock()

    def cancel(self):
        with self._lock:
            self.cancelled = True
            if self.process and self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                process = self.process

                def stop_owned():
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

                threading.Thread(target=stop_owned, daemon=True).start()

    def run(self):
        temporary = None
        try:
            stat = Path(self.source).stat()
            info = inspect_media(self.source, config=self.config)
            fingerprint = f"{self.source}:{stat.st_mtime_ns}:{stat.st_size}:{info.audio_stream_index}:{info.audio_start}:{info.start_time}:{self.info.duration}"
            folder = self.config.runtime_dir.parent / "preview-audio"
            folder.mkdir(parents=True, exist_ok=True)
            output = folder / (
                hashlib.sha256(fingerprint.encode()).hexdigest()[:24] + ".pcm"
            )
            if output.is_file() and output.stat().st_size > 0:
                if not self.cancelled:
                    self.ready.emit(str(output))
                return
            offset = info.audio_start - info.start_time
            delay = max(0, round(offset * 1000))
            trim = max(0.0, -offset)
            filters = (
                f"atrim=start={trim:.9f},asetpts=PTS-STARTPTS,adelay={delay}:all=1,apad"
            )
            temporary = output.with_suffix("." + uuid.uuid4().hex + ".partial")
            command = [
                binary("ffmpeg", self.config),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                self.source,
                "-map",
                (
                    f"0:{info.audio_stream_index}"
                    if info.audio_stream_index is not None
                    else "0:a:0"
                ),
                "-vn",
                "-sn",
                "-af",
                filters,
                "-t",
                f"{self.info.duration:.9f}",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                "-f",
                "s16le",
                "-n",
                str(temporary),
            ]
            with self._lock:
                if self.cancelled:
                    return
                self.process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
            _, errors = self.process.communicate()
            if self.cancelled:
                return
            if self.process.returncode:
                raise RuntimeError(errors.strip()[-1500:])
            if not temporary.exists() or not temporary.stat().st_size:
                raise ValueError("音轨没有可播放的采样")
            temporary.replace(output)
            # Keep at most 1 GiB of previous PCM tracks; a current long track is
            # retained even if it is itself larger than the historical cache.
            cached = sorted(
                (p for p in folder.glob("*.pcm") if p != output),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            size = output.stat().st_size
            for path in cached:
                size += path.stat().st_size
                if size > 1024**3:
                    path.unlink(missing_ok=True)
            self.ready.emit(str(output))
        except Exception as exc:
            if not self.cancelled:
                self.failed.emit(str(exc))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


class AudioPlayback(QObject):
    ready = pyqtSignal()
    error = pyqtSignal(str)
    preparing = pyqtSignal()
    PlayingState = 1
    PausedState = 2
    StoppedState = 0

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.output = None
        self.file = None
        self.path = None
        self.info = None
        self._workers = []
        self._generation = 0
        self._state = 0
        self._base_ms = 0
        self._paused_ms = 0
        self._last_ms = 0
        self._volume = 70
        self._muted = False
        self._error = ""
        self.bytes_per_second = 48000 * 2 * 2

    def set_source(self, info):
        self.stop()
        self._generation += 1
        self.info = info
        self.path = None
        self._error = ""
        for worker in self._workers:
            worker.cancel()
        if info is None:
            return
        source = getattr(info, "audio_source", None) or (
            info.path if info.kind == "video" and info.has_audio else None
        )
        if not source:
            return
        generation = self._generation
        worker = _PCMDecoder(source, info, self.config, self)
        self._workers.append(worker)
        worker.ready.connect(lambda path: self._prepared(generation, path))
        worker.failed.connect(lambda error: self._failed(generation, error))
        worker.finished.connect(lambda: self._finished(worker))
        self.preparing.emit()
        worker.start()

    def _prepared(self, generation, path):
        if generation != self._generation:
            return
        fmt = QAudioFormat()
        fmt.setSampleRate(48000)
        fmt.setChannelCount(2)
        fmt.setSampleSize(16)
        fmt.setCodec("audio/pcm")
        fmt.setByteOrder(QAudioFormat.LittleEndian)
        fmt.setSampleType(QAudioFormat.SignedInt)
        device = QAudioDeviceInfo.defaultOutputDevice()
        if device.isNull() or not device.isFormatSupported(fmt):
            self._failed(generation, "没有支持 48 kHz PCM 的音频输出设备")
            return
        if self.output:
            self.output.stop()
            self.output.deleteLater()
        self.output = QAudioOutput(device, fmt, self)
        self.output.setBufferSize(38400)
        self.output.setNotifyInterval(20)
        self.output.stateChanged.connect(self._audio_state)
        self.path = path
        self.setVolume(self._volume)
        self.ready.emit()

    def _failed(self, generation, error):
        if generation != self._generation:
            return
        self._error = error
        self.error.emit(error)

    def _finished(self, worker):
        if worker in self._workers:
            self._workers.remove(worker)
        worker.deleteLater()

    def _audio_state(self, state):
        if (
            state == QAudio.StoppedState
            and self.output
            and self.output.error() != QAudio.NoError
        ):
            self._error = f"音频设备错误（{self.output.error()}）"
            self.error.emit(self._error)

    def position(self):
        if self._state == self.PlayingState and self.output:
            # Qt counts PCM accepted by its device buffer. Subtract queued
            # samples so the preview follows audible output, not write-ahead.
            queued = max(0, self.output.bufferSize() - self.output.bytesFree())
            played = (
                self.output.processedUSecs() / 1000
                - queued * 1000 / self.bytes_per_second
            )
            self._last_ms = max(self._last_ms, self._base_ms + max(0, int(played)))
            return self._last_ms
        return self._paused_ms

    def state(self):
        return self._state

    def errorString(self):
        return self._error

    def setPosition(self, ms):
        ms = max(0, int(ms))
        playing = self._state == self.PlayingState
        if self.output:
            self.output.stop()
        if self.file:
            self.file.close()
            self.file.deleteLater()
            self.file = None
        self._base_ms = ms
        self._paused_ms = ms
        self._last_ms = ms
        self._state = self.PausedState
        if playing:
            self.play()

    def play(self):
        if self.output is None or self.path is None:
            return
        if self.file:
            self.file.close()
        self.file = QFile(self.path, self)
        if not self.file.open(QIODevice.ReadOnly):
            self._error = "无法读取音频缓存"
            self.error.emit(self._error)
            return
        self._base_ms = self._paused_ms
        self._last_ms = self._base_ms
        offset = int(self._base_ms * self.bytes_per_second / 1000) // 4 * 4
        self.file.seek(offset)
        self._state = self.PlayingState
        self.output.start(self.file)

    def pause(self):
        self._paused_ms = self.position()
        self._state = self.PausedState
        if self.output:
            self.output.stop()
        if self.file:
            self.file.close()
            self.file.deleteLater()
            self.file = None

    def stop(self):
        self._state = self.StoppedState
        self._paused_ms = 0
        self._base_ms = 0
        self._last_ms = 0
        if self.output:
            self.output.stop()
        if self.file:
            self.file.close()
            self.file.deleteLater()
            self.file = None

    def setVolume(self, value):
        self._volume = max(0, min(100, int(value)))
        if self.output:
            self.output.setVolume(0.0 if self._muted else self._volume / 100.0)

    def setMuted(self, value):
        self._muted = bool(value)
        self.setVolume(self._volume)

    def isMuted(self):
        return self._muted

    def shutdown(self):
        self.stop()
        for worker in list(self._workers):
            worker.cancel()
        for worker in list(self._workers):
            worker.wait(5000)
