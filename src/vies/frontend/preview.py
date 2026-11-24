"""Reusable media canvas, synchronized comparison and mask workspace."""

from pathlib import Path
from fractions import Fraction
import math
from PyQt5.QtCore import Qt, QRectF, QPointF, QTimer, QElapsedTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QPainter, QColor, QPen, QImage, QFont
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QComboBox,
    QSlider,
    QSpinBox,
    QTabWidget,
    QSizePolicy,
    QShortcut,
)
from .preview_audio import AudioPlayback
from .decoding import FrameDecoder, timeline_frame_count, timeline_index


def button(text, tip, callback=None):
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    if callback:
        b.clicked.connect(callback)
    return b


def timecode(seconds):
    ms = round(max(0, seconds) * 1000)
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


class MediaCanvas(QWidget):
    strokeStarted = pyqtSignal(float, float, int)
    strokeMoved = pyqtSignal(float, float, int)
    strokeFinished = pyqtSignal()
    zoomChanged = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(180, 120)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.original = QImage()
        self.result = QImage()
        self.mask = QImage()
        self.mode = "原始画面"
        self.zoom = 1.0
        self.pan = QPointF()
        self.swipe = 0.5
        self.opacity = 0.45
        self.editing = False
        self.source_size = (1, 1)
        self._drag = None
        self._last = QPointF()
        self._button = 0
        self._rect = QRectF()
        self._cursor = None
        self.brush_size = 24.0
        self.tool = "画笔"
        self.setToolTip("滚轮缩放 · 中键拖动画面 · 双击适应窗口")

    def set_images(self, original=None, result=None):
        if original is not None:
            self.original = original
        if result is not None:
            self.result = result
        self.update()

    def set_mask(self, image):
        self.mask = image
        self.update()

    def fit(self):
        self.zoom = 1.0
        self.pan = QPointF()
        self.zoomChanged.emit(self.zoom)
        self.update()

    def _fit_rect(self, image, area):
        if image.isNull():
            return QRectF()
        scale = (
            min(area.width() / image.width(), area.height() / image.height())
            * self.zoom
        )
        w, h = image.width() * scale, image.height() * scale
        return QRectF(
            area.center().x() - w / 2 + self.pan.x(),
            area.center().y() - h / 2 + self.pan.y(),
            w,
            h,
        )

    def _label(self, painter, text, x, y):
        font = painter.font()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        box = QRectF(x, y, metrics.horizontalAdvance(text) + 18, 24)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(17, 22, 31, 210))
        painter.drawRoundedRect(box, 5, 5)
        painter.setPen(QColor("#b3c2d7"))
        painter.drawText(box, Qt.AlignCenter, text)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#0b0e14"))
        # Quiet grid gives empty and letterboxed views a consistent workspace.
        p.setPen(QPen(QColor("#121823"), 1))
        for x in range(0, self.width(), 32):
            p.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), 32):
            p.drawLine(0, y, self.width(), y)
        area = QRectF(self.rect()).adjusted(12, 12, -12, -12)
        if self.original.isNull() and self.result.isNull():
            p.setPen(QColor("#7d8da6"))
            font = p.font()
            font.setPixelSize(17)
            p.setFont(font)
            p.drawText(
                self.rect(),
                Qt.AlignCenter,
                "导入视频或图像序列\n在这里预览与比较处理结果",
            )
            return
        has_result = not self.result.isNull()
        if self.mode == "并排对比" and has_result and not self.editing:
            left = QRectF(
                area.left(), area.top(), (area.width() - 8) / 2, area.height()
            )
            right = QRectF(left.right() + 8, area.top(), left.width(), area.height())
            self._rect = self._fit_rect(self.original, left)
            p.save()
            p.setClipRect(left)
            p.drawImage(self._rect, self.original)
            p.restore()
            p.save()
            p.setClipRect(right)
            p.drawImage(self._fit_rect(self.result, right), self.result)
            p.restore()
            self._label(p, "原始", left.left() + 8, left.top() + 8)
            self._label(p, "处理结果", right.left() + 8, right.top() + 8)
        elif self.mode == "划线对比" and has_result and not self.editing:
            self._rect = self._fit_rect(self.original, area)
            p.drawImage(self._rect, self.original)
            line = area.left() + area.width() * self.swipe
            p.save()
            p.setClipRect(QRectF(line, area.top(), area.right() - line, area.height()))
            p.drawImage(self._fit_rect(self.result, area), self.result)
            p.restore()
            p.setPen(QPen(QColor("#61a5ff"), 2))
            p.drawLine(QPointF(line, area.top()), QPointF(line, area.bottom()))
            p.setBrush(QColor("#61a5ff"))
            p.drawEllipse(QPointF(line, area.center().y()), 8, 8)
            self._label(p, "原始", area.left() + 8, area.top() + 8)
            self._label(
                p, "处理结果", max(line + 10, area.right() - 100), area.top() + 8
            )
        else:
            image = (
                self.result
                if self.mode == "处理结果" and has_result and not self.editing
                else self.original
            )
            self._rect = self._fit_rect(image, area)
            p.drawImage(self._rect, image)
            if self.editing and not self.mask.isNull():
                p.setOpacity(self.opacity)
                p.drawImage(self._rect, self.mask)
                p.setOpacity(1.0)
            self._label(
                p,
                (
                    "掩码编辑"
                    if self.editing
                    else ("处理结果" if image is self.result else "原始")
                ),
                area.left() + 8,
                area.top() + 8,
            )
        if (
            self.editing
            and self._cursor is not None
            and self.tool in ("画笔", "橡皮擦", "涂鸦")
        ):
            scale = self._rect.width() / max(1, self.source_size[0])
            r = max(2, self.brush_size * scale / 2)
            p.setBrush(Qt.NoBrush)
            p.setPen(
                QPen(
                    QColor("#fff0b5") if self.tool == "橡皮擦" else QColor("#b6d5ff"), 1
                )
            )
            p.drawEllipse(self._cursor, r, r)

    def _point(self, pos):
        if self._rect.isEmpty() or not self._rect.contains(pos):
            return None
        return (
            min(
                self.source_size[0] - 1,
                max(
                    0.0,
                    (pos.x() - self._rect.left())
                    / self._rect.width()
                    * self.source_size[0],
                ),
            ),
            min(
                self.source_size[1] - 1,
                max(
                    0.0,
                    (pos.y() - self._rect.top())
                    / self._rect.height()
                    * self.source_size[1],
                ),
            ),
        )

    def mousePressEvent(self, event):
        self.setFocus()
        pos = QPointF(event.pos())
        self._last = pos
        self._button = int(event.button())
        if event.button() == Qt.MiddleButton or (event.modifiers() & Qt.AltModifier):
            self._drag = "pan"
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self.editing and event.button() in (Qt.LeftButton, Qt.RightButton):
            point = self._point(pos)
            if point:
                self._drag = "stroke"
                self.strokeStarted.emit(*point, int(event.button()))
            return
        if self.mode == "划线对比" and not self.result.isNull():
            self._drag = "swipe"
            self.swipe = min(1, max(0, pos.x() / max(1, self.width())))
            self.update()
        elif event.button() == Qt.LeftButton:
            self._drag = "pan"

    def mouseMoveEvent(self, event):
        pos = QPointF(event.pos())
        self._cursor = pos
        if self._drag == "pan":
            self.pan += pos - self._last
        elif self._drag == "swipe":
            self.swipe = min(1, max(0, pos.x() / max(1, self.width())))
        elif self._drag == "stroke":
            point = self._point(pos)
            if point:
                self.strokeMoved.emit(*point, self._button)
        self._last = pos
        self.update()

    def mouseReleaseEvent(self, event):
        if self._drag == "stroke":
            self.strokeFinished.emit()
        self._drag = None
        self.setCursor(Qt.CrossCursor if self.editing else Qt.ArrowCursor)

    def leaveEvent(self, event):
        self._cursor = None
        self.update()

    def mouseDoubleClickEvent(self, event):
        if not self.editing:
            self.fit()

    def wheelEvent(self, event):
        previous = self.zoom
        self.zoom = max(
            0.1,
            min(8.0, self.zoom * (1.15 if event.angleDelta().y() > 0 else 1 / 1.15)),
        )
        self.pan *= self.zoom / previous
        self.zoomChanged.emit(self.zoom)
        self.update()
        event.accept()


class PreviewWidget(QWidget):
    error = pyqtSignal(str)
    status = pyqtSignal(str)
    frameChanged = pyqtSignal(int, QImage)
    positionChanged = pyqtSignal(float)

    def __init__(self, config, parent=None, editing=False):
        super().__init__(parent)
        self.config = config
        self.info = None
        self.result_info = None
        self.position = 0.0
        self._token = 0
        self._playing = False
        self._audio_ok = False
        self._clock = QElapsedTimer()
        self._clock_base = 0.0
        self._edit = editing
        self._source_image = QImage()
        self._result_image = QImage()
        self._current_frame = 0
        self._last_requested = -1
        runtime = config.data.get("runtime", {})
        budget = max(16, runtime.get("preview_cache_mb", 192) // 4)
        self.decoder = FrameDecoder(budget, runtime.get("decoder_max_side", 1920), self)
        self.result_decoder = FrameDecoder(
            budget, runtime.get("decoder_max_side", 1920), self
        )
        self.decoder.ready.connect(self._original_ready)
        self.result_decoder.ready.connect(self._result_ready)
        self.decoder.failed.connect(self._decode_error)
        self.result_decoder.failed.connect(self._decode_error)
        self.player = AudioPlayback(config, self)
        self.player.setVolume(70)
        self.player.error.connect(self._audio_error)
        self.player.ready.connect(self._audio_ready)
        self.player.preparing.connect(
            lambda: self.status.emit("正在后台准备音轨，画面可先预览")
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        header = QHBoxLayout()
        self.metadata = QLabel("没有选择素材")
        self.metadata.setObjectName("previewMetadata")
        header.addWidget(self.metadata, 1)
        self.mode = QComboBox()
        self.mode.addItems(["原始画面", "处理结果", "并排对比", "划线对比"])
        self.mode.setMinimumWidth(112)
        self.mode.currentTextChanged.connect(self._set_mode)
        header.addWidget(self.mode)
        self.fit_button = button("适应", "恢复适应窗口", lambda: self.canvas.fit())
        header.addWidget(self.fit_button)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(42)
        header.addWidget(self.zoom_label)
        layout.addLayout(header)
        self.canvas = MediaCanvas()
        self.canvas.editing = editing
        self.canvas.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z:.0%}"))
        layout.addWidget(self.canvas, 1)
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setObjectName("previewTimeline")
        self.timeline.setRange(0, 0)
        self.timeline.sliderPressed.connect(self.pause)
        self.timeline.valueChanged.connect(self._slider_changed)
        layout.addWidget(self.timeline)
        controls = QHBoxLayout()
        controls.setSpacing(7)
        self.prev_button = button("◀", "上一帧  ←", lambda: self.step(-1))
        self.play_button = button("▶", "播放 / 暂停  空格", self.toggle_play)
        self.play_button.setObjectName("previewPlay")
        self.next_button = button("▶|", "下一帧  →", lambda: self.step(1))
        for b in (self.prev_button, self.play_button, self.next_button):
            controls.addWidget(b)
        self.time_label = QLabel("00:00:00.000 / 00:00:00.000")
        self.time_label.setMinimumWidth(208)
        controls.addWidget(self.time_label)
        controls.addStretch()
        controls.addWidget(QLabel("帧"))
        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(1, 1)
        self.frame_spin.setFixedWidth(76)
        self.frame_spin.valueChanged.connect(self._frame_selected)
        controls.addWidget(self.frame_spin)
        self.mute = button("♪", "声音开关", self.toggle_mute)
        controls.addWidget(self.mute)
        self.volume = QSlider(Qt.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(70)
        self.volume.setFixedWidth(70)
        self.volume.valueChanged.connect(self.player.setVolume)
        controls.addWidget(self.volume)
        layout.addLayout(controls)
        self.timer = QTimer(self)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self._tick)
        self._shortcuts = []
        for key, fn in [
            ("Space", self.toggle_play),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
        ]:
            shortcut = QShortcut(key, self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(fn)
            self._shortcuts.append(shortcut)
        self.mode.setVisible(not editing)
        self.setEnabled(False)

    def set_source(self, info):
        self.pause()
        self.info = info
        self.position = 0.0
        self._last_requested = -1
        self._token += 1
        self._source_image = QImage()
        self.canvas.set_images(original=QImage())
        self.canvas.fit()
        self.player.stop()
        self._audio_ok = False
        if info is None:
            self.setEnabled(False)
            self.metadata.setText("没有选择素材")
            self.player.set_source(None)
            return
        self.setEnabled(True)
        self.canvas.source_size = (info.width, info.height)
        self.metadata.setText(
            f'{info.width} × {info.height}   ·   {float(Fraction(info.fps)):.3f} fps   ·   {"有音轨" if info.has_audio else "无音轨"}'
        )
        self.metadata.setToolTip(info.path)
        self.timeline.setRange(0, max(0, round(info.duration * 1000)))
        self.frame_spin.setRange(1, timeline_frame_count(info))
        if info.kind == "video":
            count_label = "实际" if info.frame_count_exact else "估计"
            self.frame_spin.setToolTip(
                f"按 {info.rate:.3f} fps 的时间线刻度定位；源文件{count_label} {info.frame_count} 帧"
            )
        else:
            self.frame_spin.setToolTip("图像序列中的实际帧编号")
        audio_source = getattr(info, "audio_source", None) or (
            info.path if info.kind == "video" and info.has_audio else None
        )
        if audio_source and not self._edit:
            self.player.set_source(info)
        else:
            self.player.set_source(None)
        self.mute.setEnabled(bool(audio_source))
        self.volume.setEnabled(bool(audio_source))
        self.seek(0.0)

    def set_result(self, info):
        self.result_info = info
        self._result_image = QImage()
        self.canvas.set_images(result=QImage())
        self._last_requested = -1
        if self.info:
            self._request()
        if info and self.mode.currentIndex() == 0:
            self.mode.setCurrentText("并排对比")

    def _set_mode(self, value):
        self.canvas.mode = value
        self.canvas.update()

    def _slider_changed(self, value):
        if self.info:
            self.pause()
            self.seek(value / 1000.0)

    def _frame_selected(self, value):
        if self.info:
            self.pause()
            self.seek((value - 1) / float(Fraction(self.info.fps)))

    def seek(self, seconds):
        if not self.info:
            return
        self.position = max(
            0,
            min(seconds, self._last_position()),
        )
        self._clock_base = self.position
        self._clock.restart()
        if self._audio_ok:
            self.player.setPosition(round(self.position * 1000))
        self._update_controls()
        self._request()

    def _last_position(self):
        return (timeline_frame_count(self.info) - 1) / float(Fraction(self.info.fps))

    def step(self, direction):
        if not self.info:
            return
        self.pause()
        self.seek(
            (timeline_index(self.info, self.position) + direction)
            / float(Fraction(self.info.fps))
        )

    def toggle_play(self):
        if self._playing:
            self.pause()
            return
        if not self.info:
            return
        if self.position >= self._last_position() - 0.001:
            self.seek(0.0)
        self._playing = True
        self.play_button.setText("Ⅱ")
        self._clock_base = self.position
        self._clock.restart()
        if self._audio_ok:
            self.player.setPosition(round(self.position * 1000))
            self.player.play()
        self.timer.start()

    def pause(self):
        self._playing = False
        self.timer.stop()
        self.player.pause()
        self.play_button.setText("▶")

    def toggle_mute(self):
        self.player.setMuted(not self.player.isMuted())
        self.mute.setText("×♪" if self.player.isMuted() else "♪")

    def _audio_error(self, *_):
        if self.info and self.info.has_audio:
            self.status.emit(
                "音轨无法播放，画面播放与导出仍可继续：" + self.player.errorString()
            )
        self._audio_ok = False
        self._clock_base = self.position
        self._clock.restart()

    def _audio_ready(self):
        self._audio_ok = True
        self.player.setPosition(round(self.position * 1000))
        if self._playing:
            self.player.play()
        self.status.emit("音轨已准备，可同步播放")

    def _tick(self):
        if not self.info:
            return
        use_audio = (
            self._audio_ok
            and self.player.state() == AudioPlayback.PlayingState
            and self.player.position() > 0
        )
        self.position = (
            self.player.position() / 1000.0
            if use_audio
            else self._clock_base + self._clock.elapsed() / 1000.0
        )
        if self.position >= self.info.duration:
            self.pause()
            self.seek(self._last_position())
            return
        self._update_controls()
        self._request()

    def _update_controls(self):
        if not self.info:
            return
        self.timeline.blockSignals(True)
        self.timeline.setValue(round(self.position * 1000))
        self.timeline.blockSignals(False)
        index = timeline_index(self.info, self.position)
        self._current_frame = max(0, index)
        self.frame_spin.blockSignals(True)
        self.frame_spin.setValue(index + 1)
        self.frame_spin.blockSignals(False)
        self.time_label.setText(
            f"{timecode(self.position)} / {timecode(self.info.duration)}"
        )
        self.positionChanged.emit(self.position)

    def _request(self):
        if not self.info:
            return
        original_index = timeline_index(self.info, self.position)
        result_index = (
            timeline_index(self.result_info, self.position) if self.result_info else -1
        )
        index = (original_index, result_index)
        if index == self._last_requested:
            return
        self._last_requested = index
        self._token += 1
        self.decoder.request(self.info, self.position, self._token)
        if self.result_info:
            self.result_decoder.request(
                self.result_info,
                min(self.position, max(0, self.result_info.duration - 0.001)),
                self._token,
            )

    def _original_ready(self, token, image, stamp):
        if token != self._token:
            return
        self._source_image = image
        self.canvas.set_images(original=image)
        self.frameChanged.emit(self._current_frame, image)

    def _result_ready(self, token, image, stamp):
        if token != self._token:
            return
        self._result_image = image
        self.canvas.set_images(result=image)

    def _decode_error(self, token, message):
        if token == self._token:
            self.pause()
            self.error.emit(message)

    def view_state(self):
        return {
            "position": self.position,
            "mode": self.mode.currentText(),
            "zoom": self.canvas.zoom,
            "pan": [self.canvas.pan.x(), self.canvas.pan.y()],
            "swipe": self.canvas.swipe,
            "volume": self.volume.value(),
            "muted": self.player.isMuted(),
        }

    def restore_view_state(self, state):
        if not isinstance(state, dict):
            return
        try:

            def finite(value, default):
                value = float(value)
                return value if math.isfinite(value) else default

            if state.get("mode") in ["原始画面", "处理结果", "并排对比", "划线对比"]:
                self.mode.setCurrentText(state["mode"])
            self.canvas.zoom = max(0.1, min(8.0, finite(state.get("zoom", 1), 1)))
            pan = state.get("pan", [0, 0])
            self.canvas.pan = QPointF(finite(pan[0], 0), finite(pan[1], 0))
            self.canvas.swipe = max(0.0, min(1.0, finite(state.get("swipe", 0.5), 0.5)))
            self.volume.setValue(int(state.get("volume", 70)))
            self.player.setMuted(bool(state.get("muted", False)))
            self.mute.setText("×♪" if self.player.isMuted() else "♪")
            self.zoom_label.setText(f"{self.canvas.zoom:.0%}")
            self.seek(finite(state.get("position", 0), 0))
            self.canvas.update()
        except (TypeError, ValueError, IndexError):
            return

    def shutdown(self):
        self.pause()
        self.player.shutdown()
        self.decoder.shutdown()
        self.result_decoder.shutdown()


class PreviewWorkbench(QWidget):
    maskReady = pyqtSignal(str)
    error = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.info = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("previewTabs")
        layout.addWidget(self.tabs)
        self.preview = PreviewWidget(config)
        self.tabs.addTab(self.preview, "画面预览")
        from .mask_editor import MaskEditor

        self.mask_editor = MaskEditor(config)
        self.tabs.addTab(self.mask_editor, "掩码编辑")
        self.preview.error.connect(self.error)
        self.preview.status.connect(self.status)
        self.mask_editor.error.connect(self.error)
        self.mask_editor.status.connect(self.status)
        self.mask_editor.maskReady.connect(self.maskReady)
        self.tabs.currentChanged.connect(self._tab_changed)

    def set_source(self, info):
        self.info = info
        self.preview.set_source(info)
        self.mask_editor.set_source(info)

    def set_result(self, info):
        self.preview.set_result(info)

    def set_mask_path(self, path):
        self.mask_editor.import_masks(path)

    def set_mask_editable(self, enabled):
        self.tabs.setTabEnabled(1, bool(enabled))
        if not enabled:
            self.tabs.setCurrentIndex(0)
            self.mask_editor.cancel_inference()

    def mask_path(self):
        return self.mask_editor.mask_path()

    def pause(self):
        self.preview.pause()
        self.mask_editor.preview.pause()

    def release_models(self):
        self.mask_editor.cancel_inference(wait=True)

    def set_processing(self, value):
        self.mask_editor.set_processing(value)

    def view_state(self):
        return {
            "tab": self.tabs.currentIndex(),
            "preview": self.preview.view_state(),
            "mask": self.mask_editor.view_state(),
        }

    def restore_view_state(self, state):
        if not isinstance(state, dict):
            return
        self.preview.restore_view_state(state.get("preview", {}))
        self.mask_editor.restore_view_state(state.get("mask", {}))
        if state.get("tab") == 1 and self.tabs.isTabEnabled(1):
            self.tabs.setCurrentIndex(1)
        else:
            self.tabs.setCurrentIndex(0)

    def shutdown(self):
        self.preview.shutdown()
        self.mask_editor.shutdown()

    def _tab_changed(self, index):
        self.pause()
        if index == 1:
            self.mask_editor.prepare()
