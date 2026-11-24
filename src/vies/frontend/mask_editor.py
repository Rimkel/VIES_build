"""Mask editing UI. Only coordinates, CPU images and job messages cross its API."""

from pathlib import Path
from dataclasses import replace
from fractions import Fraction
import json, os, signal, subprocess, sys, threading, uuid
from functools import wraps
import numpy as np
import cv2
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QColor
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QSpinBox,
    QSlider,
    QPushButton,
    QToolButton,
    QProgressBar,
    QFileDialog,
    QMessageBox,
    QShortcut,
)
from .preview import PreviewWidget, button
from vies.backend.masks import MaskStore

COLORS = np.array(
    [[0, 0, 0, 0], [83, 157, 255, 255], [255, 170, 84, 255], [187, 128, 255, 255]],
    np.uint8,
)


def ui_safe(function):
    """Report IO/input failures through the workbench instead of a Qt slot abort."""

    @wraps(function)
    def wrapped(self, *args, **kwargs):
        try:
            return function(self, *args, **kwargs)
        except Exception as exc:
            self._stroke = None
            self._work_mask = None
            self.error.emit(str(exc))

    return wrapped


class MaskProcess(QThread):
    progress = pyqtSignal(object)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, path, config, apply=None, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.config = config
        self.apply = apply
        self._process = None
        self._lock = threading.Lock()
        self._cancelled = False

    def cancel(self):
        with self._lock:
            self._cancelled = True
            process = self._process
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

                def terminate():
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

                threading.Thread(target=terminate, daemon=True).start()

    def run(self):
        try:
            env = os.environ.copy()
            env["PYTHONPATH"] = (
                str(self.config.root / "src") + os.pathsep + env.get("PYTHONPATH", "")
            )
            env["LD_LIBRARY_PATH"] = (
                str(Path(sys.prefix) / "lib")
                + os.pathsep
                + str(Path(sys.prefix) / "lib/python3.10/site-packages/torch/lib")
                + os.pathsep
                + env.get("LD_LIBRARY_PATH", "")
            )
            env["MKL_THREADING_LAYER"] = "GNU"
            with (self.path.parent / "worker.log").open("a") as errors:
                with self._lock:
                    if self._cancelled:
                        self.cancelled.emit()
                        return
                    self._process = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "vies.backend.mask_worker",
                            str(self.path),
                        ],
                        env=env,
                        cwd=self.path.parent,
                        stdout=subprocess.PIPE,
                        stderr=errors,
                        text=True,
                        bufsize=1,
                        start_new_session=True,
                    )
                result = None
                error = None
                for line in self._process.stdout:
                    try:
                        event = json.loads(line)
                        kind = event["type"]
                        payload = event["payload"]
                        if kind == "completed":
                            result = payload
                        elif kind == "failed":
                            error = (
                                payload["error"] + "\n日志：" + payload.get("log", "")
                            )
                        else:
                            self.progress.emit(payload)
                    except (ValueError, KeyError):
                        errors.write(line)
                code = self._process.wait()
            if self._cancelled:
                self.cancelled.emit()
            elif result is not None and code == 0:
                if self.apply:
                    self.apply(result)
                self.succeeded.emit(result)
            else:
                self.failed.emit(
                    error
                    or f'掩码进程退出（{code}），日志：{self.path.parent / "worker.log"}'
                )
        except Exception as exc:
            if self._cancelled:
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


class MaskLocalTask(QThread):
    progress = pyqtSignal(object)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function
        self._cancelled = False
        self.gpu = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            result = self.function(
                lambda value, message: self.progress.emit(
                    {"progress": value, "message": message}
                ),
                lambda: self._cancelled,
            )
            if self._cancelled:
                self.cancelled.emit()
            else:
                self.succeeded.emit(result or {})
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class MaskEditor(QWidget):
    maskReady = pyqtSignal(str)
    error = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.source_info = None
        self.store = None
        self._generation = 0
        self._task = None
        self._tasks = []
        self._processing = False
        self._pending_import = None
        self._pending_view_state = None
        self._frame = 0
        self._stroke = None
        self._work_mask = None
        self._busy = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self.tool = QComboBox()
        self.tool.addItems(["画笔", "橡皮擦", "正向点击", "负向点击", "涂鸦"])
        self.tool.setMinimumWidth(102)
        tools.addWidget(self.tool)
        self.object = QComboBox()
        for i in range(1, config.data["segmentation"].get("objects", 3) + 1):
            self.object.addItem(f"目标 {i}", i)
        tools.addWidget(self.object)
        self.brush = QSpinBox()
        self.brush.setRange(1, 256)
        self.brush.setSuffix(" px")
        self.brush.setValue(config.data["segmentation"].get("brush_size", 24))
        self.brush.setToolTip("画笔直径，以原图像素计算")
        self.brush.setFixedWidth(78)
        tools.addWidget(self.brush)
        self.undo_button = button("撤销", "撤销上一笔或传播  Ctrl+Z", self.undo)
        self.reset_button = button(
            "清空此帧", "清除当前帧的所有目标和标注", self.reset_frame
        )
        tools.addStretch()
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(
            round(config.data["segmentation"].get("opacity", 0.45) * 100)
        )
        self.opacity.setFixedWidth(70)
        tools.addWidget(QLabel("透明度"))
        tools.addWidget(self.opacity)
        layout.addLayout(tools)
        self.preview = PreviewWidget(config, editing=True)
        layout.addWidget(self.preview, 1)
        self.preview.canvas.strokeStarted.connect(self._stroke_start)
        self.preview.canvas.strokeMoved.connect(self._stroke_move)
        self.preview.canvas.strokeFinished.connect(self._stroke_end)
        self.preview.frameChanged.connect(self._frame_ready)
        self.preview.error.connect(self.error)
        self.preview.status.connect(self.status)
        self.tool.currentTextChanged.connect(self._tool_changed)
        self.brush.valueChanged.connect(
            lambda x: setattr(self.preview.canvas, "brush_size", x)
        )
        self.opacity.valueChanged.connect(self._opacity_changed)
        actions = QHBoxLayout()
        self.annotation = QLabel("先导入素材，再在目标上绘制掩码")
        self.annotation.setObjectName("maskAnnotation")
        self.annotation.setWordWrap(True)
        actions.addWidget(self.annotation, 1)
        self.anchor_list = QComboBox()
        self.anchor_list.setMinimumWidth(110)
        self.anchor_list.setToolTip("跳转到已标注的关键帧")
        self.anchor_list.activated.connect(self._jump_anchor)
        actions.addWidget(self.anchor_list)
        actions.addWidget(self.undo_button)
        actions.addWidget(self.reset_button)
        layout.addLayout(actions)
        actions = QHBoxLayout()
        actions.addStretch()
        self.import_button = button(
            "导入掩码", "导入与素材对应的标签或二值 PNG 序列", self._choose_import
        )
        actions.addWidget(self.import_button)
        self.export_button = button("导出掩码", "导出完整掩码序列", self._choose_export)
        actions.addWidget(self.export_button)
        self.propagate = QPushButton("传播到全部帧")
        self.propagate.setObjectName("Primary")
        self.propagate.clicked.connect(self.propagate_masks)
        actions.addWidget(self.propagate)
        layout.addLayout(actions)
        footer = QHBoxLayout()
        self.message = QLabel("画笔直接编辑 · 点击自动分割 · 右键标记背景 · 中键平移")
        self.message.setWordWrap(True)
        footer.addWidget(self.message, 1)
        self.progress = QProgressBar()
        self.progress.setFixedWidth(120)
        self.progress.setRange(0, 100)
        self.progress.hide()
        footer.addWidget(self.progress)
        self.cancel = button("取消", "停止当前掩码操作", self.cancel_inference)
        self.cancel.hide()
        footer.addWidget(self.cancel)
        layout.addLayout(footer)
        self._undo_shortcut = QShortcut("Ctrl+Z", self)
        self._undo_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._undo_shortcut.activated.connect(self.undo)
        self._tool_changed(self.tool.currentText())
        self._opacity_changed(self.opacity.value())
        self._refresh_enabled()

    def set_source(self, info):
        self.cancel_inference()
        self.preview.pause()
        self._generation += 1
        self._busy = False
        self.progress.hide()
        self.cancel.hide()
        self.source_info = info
        self.store = None
        self._pending_import = None
        self._frame = 0
        self._stroke = None
        self._work_mask = None
        self.preview.set_source(None)
        self.preview.canvas.set_mask(QImage())
        self.annotation.setText("切换到掩码编辑时会准备素材")
        self.message.setText("画笔直接编辑 · 点击自动分割 · 右键标记背景 · 中键平移")
        self._refresh_enabled()

    @ui_safe
    def prepare(self):
        if self.source_info is None or self._busy:
            return
        if self.store is not None and self.store.ready:
            return
        self.store = MaskStore(self.source_info, self.config)
        store = self.store
        path = store.root / "operations" / uuid.uuid4().hex / "request.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "operation": "prepare",
                    "media": self.source_info.to_dict(),
                    "config": str(self.config.path),
                },
                ensure_ascii=False,
            )
        )

        def apply(result):
            store.prepare()

        self._launch(path, apply, self._prepared, "正在准备可编辑的视频帧", gpu=False)

    @ui_safe
    def _prepared(self, result):
        info = replace(
            self.store.info,
            path=str(self.store.frames),
            kind="sequence",
            rotation=0,
            has_audio=False,
            audio_source=None,
        )
        self.preview.set_source(info)
        self.preview.canvas.source_size = (
            self.store.info.width,
            self.store.info.height,
        )
        self.annotation.setText(
            f"{self.store.count} 帧 · {len(self.store.annotations)} 个标注帧"
        )
        self.message.setText("画笔直接编辑 · 点击自动分割 · 右键标记背景 · 中键平移")
        self._update_anchors()
        self._refresh_enabled()
        if self._pending_view_state is not None:
            state = self._pending_view_state
            self._pending_view_state = None
            self.preview.restore_view_state(state)
        if self._pending_import:
            path = self._pending_import
            self._pending_import = None
            self.import_masks(path)
        elif self.store.has_masks():
            self.maskReady.emit(str(self.store.path))

    def _launch(self, path, apply, callback, message, gpu=True):
        if gpu and self._processing:
            self.error.emit("任务队列正在使用模型，请在处理结束后使用智能掩码")
            return
        self.preview.pause()
        self._busy = True
        self._refresh_enabled()
        self.message.setText(message)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.cancel.show()
        generation = self._generation
        task = MaskProcess(path, self.config, apply, parent=self)
        task.gpu = gpu
        self._task = task
        self._tasks.append(task)
        task.progress.connect(lambda data: self._task_progress(generation, data))
        task.succeeded.connect(
            lambda data: self._task_success(generation, callback, data)
        )
        task.failed.connect(lambda error: self._task_error(generation, error))
        task.cancelled.connect(lambda: self._task_cancelled(generation))
        task.finished.connect(lambda: self._task_finished(task))
        task.start()

    def _launch_local(self, function, callback, message):
        self.preview.pause()
        self._busy = True
        self._refresh_enabled()
        self.message.setText(message)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.cancel.show()
        generation = self._generation
        task = MaskLocalTask(function, parent=self)
        self._task = task
        self._tasks.append(task)
        task.progress.connect(lambda data: self._task_progress(generation, data))
        task.succeeded.connect(
            lambda data: self._task_success(generation, callback, data)
        )
        task.failed.connect(lambda error: self._task_error(generation, error))
        task.cancelled.connect(lambda: self._task_cancelled(generation))
        task.finished.connect(lambda: self._task_finished(task))
        task.start()

    def _task_progress(self, generation, data):
        if generation != self._generation:
            return
        self.message.setText(data.get("message", "处理中"))
        if data.get("progress") is None:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(round(data["progress"] * 100))

    def _clear_busy(self):
        self._busy = False
        self.progress.hide()
        self.cancel.hide()
        self._refresh_enabled()

    def _task_success(self, generation, callback, data):
        if generation != self._generation:
            return
        self._clear_busy()
        callback(data)

    def _task_error(self, generation, message):
        if generation != self._generation:
            return
        self._clear_busy()
        self.message.setText("操作未完成，可查看详细错误后重试")
        self.error.emit(message)

    def _task_cancelled(self, generation):
        if generation != self._generation:
            return
        self._clear_busy()
        self.message.setText("已停止掩码操作；已有标注仍保留")

    def _task_finished(self, task):
        if self._task is task:
            self._task = None
        if task in self._tasks:
            self._tasks.remove(task)
        task.deleteLater()

    def _refresh_enabled(self):
        ready = self.store is not None and self.store.ready and not self._busy
        for widget in (
            self.tool,
            self.object,
            self.brush,
            self.undo_button,
            self.reset_button,
            self.anchor_list,
            self.import_button,
            self.export_button,
        ):
            widget.setEnabled(ready)
        self.propagate.setEnabled(
            ready and not self._processing and self.store.has_masks()
        )
        self.preview.canvas.editing = ready
        self.preview.canvas.setCursor(Qt.CrossCursor if ready else Qt.ArrowCursor)
        self.preview.setEnabled(ready)
        if self._processing and ready:
            self.message.setText("视频任务处理中；画笔可用，智能分割与传播暂时停用")

    def set_processing(self, value):
        self._processing = bool(value)
        if value and any(getattr(task, "gpu", False) for task in self._tasks):
            self.cancel_inference(wait=True)
        self._refresh_enabled()

    def cancel_inference(self, wait=False):
        for task in self._tasks:
            task.cancel()
        if wait:
            for task in list(self._tasks):
                task.wait(5000)

    def mask_path(self):
        return (
            str(self.store.path)
            if self.store is not None and self.store.ready and self.store.has_masks()
            else None
        )

    def _tool_changed(self, name):
        self.preview.canvas.tool = name
        self.preview.canvas.brush_size = self.brush.value()
        self.preview.canvas.update()

    def _opacity_changed(self, value):
        self.preview.canvas.opacity = value / 100.0
        self.preview.canvas.update()

    def _frame_ready(self, index, image):
        self._frame = index
        self._update_overlay()

    def _update_overlay(self):
        if not self.store or not self.store.ready:
            return
        mask = (
            self._work_mask
            if self._work_mask is not None
            else self.store.read(self._frame)
        )
        rgba = COLORS[np.clip(mask, 0, len(COLORS) - 1)]
        image = QImage(
            rgba.data,
            rgba.shape[1],
            rgba.shape[0],
            rgba.strides[0],
            QImage.Format_RGBA8888,
        ).copy()
        self.preview.canvas.set_mask(image)
        self.annotation.setText(
            f"第 {self._frame+1} / {self.store.count} 帧 · {len(self.store.annotations)} 个标注帧"
        )

    def _update_anchors(self):
        self.anchor_list.clear()
        self.anchor_list.addItem("标注帧", None)
        if self.store:
            for index in sorted(self.store.annotations):
                self.anchor_list.addItem(f"第 {index+1} 帧", index)

    def _jump_anchor(self, index):
        value = self.anchor_list.itemData(index)
        if value is not None:
            self.preview.pause()
            self.preview.seek(value / float(Fraction(self.store.info.fps)))

    @ui_safe
    def _stroke_start(self, x, y, mouse_button):
        if not self.store or not self.store.ready or self._busy:
            return
        self.preview.pause()
        tool = self.tool.currentText()
        if tool in ("正向点击", "负向点击", "涂鸦") and self._processing:
            self.status.emit("视频任务结束后可使用智能分割；现在仍可用画笔编辑")
            return
        self.store.checkpoint([self._frame])
        self._work_mask = self.store.read(self._frame)
        self._stroke = {
            "points": [(x, y)],
            "object": (
                0
                if mouse_button == Qt.RightButton or tool == "橡皮擦"
                else self.object.currentData()
            ),
            "size": self.brush.value(),
            "tool": tool,
            "frame": self._frame,
        }
        if tool in ("画笔", "橡皮擦"):
            self._draw_segment((x, y), (x, y))
            self._update_overlay()
        elif tool in ("正向点击", "负向点击"):
            positive = tool == "正向点击" and mouse_button != Qt.RightButton
            key = f"{self._frame}:{self.object.currentData()}"
            clicks = self.store.clicks.setdefault(key, [])
            clicks.append({"x": x, "y": y, "positive": positive})
            self.store.save_metadata()
            index = self._frame
            store = self.store
            path = store.request(
                "click", index, object=self.object.currentData(), clicks=clicks
            )
            self._stroke = None
            self._work_mask = None
            self._launch(
                path,
                lambda result: store.apply_result(result["output"], result["indices"]),
                self._inferred,
                "正在分割目标",
            )

    def _draw_segment(self, a, b):
        stroke = self._stroke
        label = stroke["object"]
        width = stroke["size"]
        a = tuple(round(v) for v in a)
        b = tuple(round(v) for v in b)
        cv2.line(self._work_mask, a, b, label, width)
        cv2.circle(self._work_mask, b, max(1, width // 2), label, -1)

    @ui_safe
    def _stroke_move(self, x, y, mouse_button):
        if self._stroke is None:
            return
        last = self._stroke["points"][-1]
        self._stroke["points"].append((x, y))
        if self._stroke["tool"] in ("画笔", "橡皮擦"):
            self._draw_segment(last, (x, y))
            self._update_overlay()
        elif self._stroke["tool"] == "涂鸦":
            # Preview scribble pixels while the model waits until release.
            self._draw_segment(last, (x, y))
            self._update_overlay()

    @ui_safe
    def _stroke_end(self):
        if self._stroke is None:
            return
        stroke = self._stroke
        self._stroke = None
        index = stroke["frame"]
        store = self.store
        if stroke["tool"] == "涂鸦":
            strokes = store.scribbles.setdefault(str(index), [])
            strokes.append({k: stroke[k] for k in ("points", "object", "size")})
            store.save_metadata()
            self._work_mask = None
            path = store.request("scribble", index, strokes=strokes)
            self._launch(
                path,
                lambda result: store.apply_result(result["output"], result["indices"]),
                self._inferred,
                "正在根据涂鸦生成掩码",
            )
        else:
            store.write(index, self._work_mask)
            self._work_mask = None
            self._inferred({})

    @ui_safe
    def _inferred(self, data):
        self._work_mask = None
        self._update_overlay()
        self._update_anchors()
        self._refresh_enabled()
        self.maskReady.emit(str(self.store.path))
        self.message.setText("标注已保存。可继续编辑，或传播到视频的其他帧。")

    @ui_safe
    def undo(self):
        if self.store and self.store.ready and not self._busy and self.store.undo():
            self._work_mask = None
            self._inferred({})

    @ui_safe
    def reset_frame(self):
        if self.store and self.store.ready and not self._busy:
            self.store.reset(self._frame)
            self._work_mask = None
            self._inferred({})

    @ui_safe
    def propagate_masks(self):
        if not self.store or self._busy or self._processing:
            return
        store = self.store
        store.checkpoint(range(store.count))
        path = store.request("propagate", self._frame)
        self._launch(
            path,
            lambda result: store.apply_result(
                result["output"], result["indices"], annotate=False
            ),
            self._inferred,
            "正在传播标注到全部帧",
        )

    def _choose_import(self):
        path = QFileDialog.getExistingDirectory(self, "选择掩码序列目录")
        if path:
            self.import_masks(path)

    @ui_safe
    def import_masks(self, path):
        if self.source_info is None:
            self.error.emit("请先选择素材，再导入掩码")
            return
        if not self.store or not self.store.ready:
            self._pending_import = str(path)
            self.prepare()
            return
        if self._busy:
            self.error.emit("当前掩码操作尚未结束")
            return
        if Path(path).resolve() == self.store.path.resolve():
            self._inferred({})
            return
        store = self.store
        self._launch_local(
            lambda progress, cancelled: store.import_masks(path, progress, cancelled),
            self._inferred,
            "正在导入掩码",
        )

    @ui_safe
    def _choose_export(self):
        if not self.store or not self.store.ready:
            return
        parent = QFileDialog.getExistingDirectory(self, "选择导出掩码的父目录")
        if not parent:
            return
        destination = Path(parent) / (Path(self.source_info.path).stem + "-masks")
        if destination.exists():
            destination = destination.with_name(
                destination.name + "-" + uuid.uuid4().hex[:6]
            )
        store = self.store

        def export(progress, cancelled):
            import shutil

            destination.mkdir(exist_ok=False)
            try:
                for i, file in enumerate(sorted(store.path.iterdir())):
                    if cancelled():
                        raise InterruptedError("已取消掩码导出")
                    if file.is_file():
                        shutil.copy2(file, destination / file.name)
                    progress(
                        min(1.0, (i + 1) / (store.count + 1)), "正在导出完整掩码序列"
                    )
                return {"destination": str(destination)}
            except BaseException:
                shutil.rmtree(destination, ignore_errors=True)
                raise

        self._launch_local(
            export,
            lambda data: self.status.emit(f'完整掩码序列已保存：{data["destination"]}'),
            "正在导出掩码",
        )

    def view_state(self):
        return {
            "preview": self.preview.view_state(),
            "tool": self.tool.currentText(),
            "object": self.object.currentData(),
            "brush_size": self.brush.value(),
            "opacity": self.opacity.value(),
        }

    def restore_view_state(self, state):
        if not isinstance(state, dict):
            return
        try:
            if self.tool.findText(state.get("tool", "")) >= 0:
                self.tool.setCurrentText(state["tool"])
            index = self.object.findData(state.get("object", 1))
            if index >= 0:
                self.object.setCurrentIndex(index)
            self.brush.setValue(int(state.get("brush_size", self.brush.value())))
            self.opacity.setValue(int(state.get("opacity", self.opacity.value())))
            if self.store and self.store.ready:
                self.preview.restore_view_state(state.get("preview", {}))
            else:
                self._pending_view_state = state.get("preview", {})
        except (TypeError, ValueError):
            return

    def shutdown(self):
        self.cancel_inference()
        for task in list(self._tasks):
            task.wait(5000)
        self.preview.shutdown()
