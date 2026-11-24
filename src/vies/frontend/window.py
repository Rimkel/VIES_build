"""The desktop workbench. UI state stays here; processing stays in backend services."""

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import base64, json, time, uuid
from fractions import Fraction
from PyQt5.QtCore import (
    Qt,
    QObject,
    pyqtSignal,
    QRunnable,
    QThreadPool,
    QTimer,
    QSize,
    QUrl,
)
from PyQt5.QtGui import QPixmap, QImage, QIcon, QDesktopServices, QColor, QKeySequence
from PyQt5.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QMenu,
    QAction,
    QFileDialog,
    QMessageBox,
    QDockWidget,
    QListWidget,
    QListWidgetItem,
    QAbstractItemView,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QProgressBar,
    QPlainTextEdit,
    QLineEdit,
    QComboBox,
    QCheckBox,
    QSpinBox,
    QDoubleSpinBox,
    QFormLayout,
    QScrollArea,
    QFrame,
    QDialog,
    QDialogButtonBox,
    QInputDialog,
    QStackedWidget,
    QShortcut,
    QSizePolicy,
)
from vies.backend.contracts import MediaInfo, Step, OutputSpec, JobRequest
from vies.backend.service import BackendService, TERMINAL, atomic_json
from .forms import ParameterForm, MethodPicker
from .icons import icon
from .delegates import AssetDelegate, StepDelegate


class _Signals(QObject):
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()


class _Task(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = _Signals()

    def run(self):
        try:
            self.signals.completed.emit(self.function())
        except Exception as exc:
            self.signals.failed.emit(str(exc))
        finally:
            self.signals.finished.emit()


class _EventBridge(QObject):
    received = pyqtSignal(object)


def _label(text, name=None, wrap=False):
    w = QLabel(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def _button(text, kind=None, name="Quiet", parent=None):
    w = QPushButton(text, parent)
    w.setObjectName(name)
    if kind:
        w.setIcon(icon(kind, "#ffffff" if name == "Primary" else "#a9bdd8"))
    w.setCursor(Qt.PointingHandCursor)
    return w


def _rule():
    w = QFrame()
    w.setObjectName("Rule")
    w.setFixedHeight(1)
    return w


def _duration(seconds):
    seconds = max(0, seconds)
    return f"{int(seconds)//60:02d}:{int(seconds)%60:02d}.{int(seconds*1000)%1000:03d}"


def _media_summary(info):
    return (
        f"{info.width} × {info.height}  ·  {info.rate:.3f}".rstrip("0").rstrip(".")
        + " fps  ·  "
        + _duration(info.duration)
    )


class SettingsDialog(QDialog):
    def __init__(self, config, preferences, parent=None):
        super().__init__(parent)
        self.setWindowTitle("工作台设置")
        self.resize(540, 440)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 22)
        root.setSpacing(16)
        root.addWidget(_label("运行与保存", "Heading"))
        form = QFormLayout()
        form.setVerticalSpacing(15)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        runtime = config.data["runtime"]
        self.device = QComboBox()
        self.device.setEditable(True)
        for value in ["cuda:0", "cuda:1", "cpu"]:
            self.device.addItem(value)
        self.device.setCurrentText(preferences.get("device", runtime["device"]))
        form.addRow("处理设备", self.device)
        self.output = QLineEdit(preferences.get("outputs_dir", runtime["outputs_dir"]))
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.output, 1)
        choose = _button("", "folder")
        choose.setToolTip("选择默认输出目录")
        choose.clicked.connect(lambda: self._choose(self.output))
        layout.addWidget(choose)
        form.addRow("默认输出目录", row)
        self.cache = QLineEdit(preferences.get("cache_dir", runtime["cache_dir"]))
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.cache, 1)
        choose = _button("", "folder")
        choose.clicked.connect(lambda: self._choose(self.cache))
        layout.addWidget(choose)
        form.addRow("任务缓存目录", row)
        self.preview_cache = QSpinBox()
        self.preview_cache.setRange(32, 4096)
        self.preview_cache.setSuffix(" MB")
        self.preview_cache.setValue(
            preferences.get("preview_cache_mb", runtime.get("preview_cache_mb", 192))
        )
        form.addRow("预览缓存上限", self.preview_cache)
        self.threads = QSpinBox()
        self.threads.setRange(1, 32)
        self.threads.setValue(preferences.get("threads", runtime.get("threads", 4)))
        form.addRow("CPU 线程数", self.threads)
        root.addLayout(form)
        root.addWidget(
            _label(
                "设备编号对应系统显卡编号。部分模型需要 CUDA。缓存目录和预览缓存设置在下次启动时生效。",
                "Subtle",
                True,
            )
        )
        root.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存设置")
        buttons.button(QDialogButtonBox.Save).setObjectName("Primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _choose(self, field):
        path = QFileDialog.getExistingDirectory(self, "选择目录", field.text())
        if path:
            field.setText(path)

    def _accept(self):
        import re

        if not re.fullmatch(r"cpu|cuda:\d+", self.device.currentText().strip()):
            QMessageBox.warning(
                self, "设备名称无效", "请输入 cpu 或 cuda:0 这样的设备名称。"
            )
            return
        if not self.output.text().strip() or not self.cache.text().strip():
            QMessageBox.warning(self, "目录不能为空", "请设置输出目录和缓存目录。")
            return
        self.accept()

    def values(self):
        return {
            "device": self.device.currentText().strip(),
            "outputs_dir": self.output.text().strip(),
            "cache_dir": self.cache.text().strip(),
            "preview_cache_mb": self.preview_cache.value(),
            "threads": self.threads.value(),
        }


class MainWindow(QMainWindow):
    """Owns editable workspace state, never live model objects."""

    def __init__(self, config, parent=None, service=None):
        super().__init__(parent)
        self.config = config
        self.methods = config.list_methods()
        self.assets = {}
        self.active_asset = None
        self._restoring = False
        self._submitting = False
        self._closing = False
        self._tasks = set()
        self._job_rows = {}
        self._shown_results = set()
        self._log_job = None
        self._workspace_file = None
        self._dirty = False
        self.state_dir = config.root / ".runtime"
        self.preference_path = self.state_dir / "ui-settings.json"
        self.autosave_path = self.state_dir / "workspace.json"
        self.preferences = self._read_json(self.preference_path, {})
        for key in (
            "device",
            "outputs_dir",
            "cache_dir",
            "preview_cache_mb",
            "threads",
        ):
            if key in self.preferences:
                config.data["runtime"][key] = self.preferences[key]
        self.bridge = _EventBridge(self)
        self.bridge.received.connect(self._on_job_event)
        self.service = service or BackendService(config, self.bridge.received.emit)
        if service:
            service.on_event = self.bridge.received.emit
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(3)
        self.setWindowTitle("VIES · 视频处理工作台")
        self.setWindowIcon(icon("video", "#72abff", 32))
        self.resize(
            config.data["ui"].get("width", 1600), config.data["ui"].get("height", 1000)
        )
        self.setMinimumSize(1100, 720)
        self.setDockNestingEnabled(False)
        self._build_topbar()
        self._build_center()
        self._build_library()
        self._build_inspector()
        self._build_queue()
        self._build_view_menu()
        self._build_status()
        self.setCorner(Qt.BottomLeftCorner, Qt.BottomDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.BottomDockWidgetArea)
        self.resizeDocks(
            [self.library_dock, self.inspector_dock], [235, 340], Qt.Horizontal
        )
        self.resizeDocks([self.queue_dock], [205], Qt.Vertical)
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(700)
        self.save_timer.timeout.connect(self._autosave)
        self.queue_timer = QTimer(self)
        self.queue_timer.setInterval(350)
        self.queue_timer.timeout.connect(self._refresh_queue)
        self.queue_timer.start()
        self.log_timer = QTimer(self)
        self.log_timer.setInterval(1800)
        self.log_timer.timeout.connect(self._refresh_log)
        self.log_timer.start()
        self._shortcuts()
        self._refresh_queue()
        self._update_start_state()
        QTimer.singleShot(0, self._restore_autosave)

    @staticmethod
    def _read_json(path, fallback):
        try:
            return json.loads(Path(path).read_text(encoding="utf8"))
        except (OSError, ValueError):
            return fallback

    def _run_async(self, function, completed, error=None, finished=None):
        task = _Task(function)
        self._tasks.add(task)
        task.signals.completed.connect(completed)
        task.signals.failed.connect(error or self._show_error)

        def release():
            self._tasks.discard(task)
            if finished and not self._closing:
                finished()

        task.signals.finished.connect(release)
        self.pool.start(task)

    def _build_topbar(self):
        bar = QWidget()
        bar.setObjectName("TopBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(20, 11, 18, 11)
        row.setSpacing(12)
        brand = QHBoxLayout()
        brand.setSpacing(11)
        brand.addWidget(_label("VIES", "Brand"))
        brand.addWidget(_label("视频处理工作台", "BrandSub"))
        row.addLayout(brand)
        divider = QFrame()
        divider.setFrameShape(QFrame.VLine)
        divider.setStyleSheet("color:#354057;")
        divider.setFixedHeight(25)
        row.addWidget(divider)
        self.workspace_title = _label("未命名工作区", "Subtle")
        row.addWidget(self.workspace_title)
        row.addStretch()
        self.import_button = QToolButton()
        self.import_button.setObjectName("Primary")
        self.import_button.setText("导入素材")
        self.import_button.setIcon(icon("import", "#ffffff"))
        self.import_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.import_button.setPopupMode(QToolButton.MenuButtonPopup)
        self.import_button.clicked.connect(self.import_video)
        menu = QMenu(self)
        menu.addAction(icon("video"), "导入视频…", self.import_video)
        menu.addAction(icon("image"), "导入图像序列…", self.import_sequence)
        self.import_button.setMenu(menu)
        row.addWidget(self.import_button)
        save = _button("保存工作区", "save")
        save.clicked.connect(self.save_workspace)
        row.addWidget(save)
        self.queue_button = _button("任务队列", "queue")
        self.queue_button.setCheckable(True)
        self.queue_button.setChecked(True)
        row.addWidget(self.queue_button)
        self.view_button = QToolButton()
        self.view_button.setIcon(icon("layout"))
        self.view_button.setObjectName("Quiet")
        self.view_button.setToolTip("布局与工作区")
        self.view_button.setPopupMode(QToolButton.InstantPopup)
        row.addWidget(self.view_button)
        settings = _button("", "settings")
        settings.setToolTip("工作台设置")
        settings.clicked.connect(self.show_settings)
        row.addWidget(settings)
        self.setMenuWidget(bar)

    def _build_center(self):
        from .preview import PreviewWorkbench

        center = QWidget()
        column = QVBoxLayout(center)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        context = QWidget()
        context.setObjectName("Panel")
        row = QHBoxLayout(context)
        row.setContentsMargins(18, 10, 16, 10)
        self.source_title = _label("画面预览", "Heading")
        self.source_title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.source_title, 1)
        self.use_result_button = _button("作为新素材", "copy")
        self.use_result_button.setToolTip("使用当前结果继续编辑")
        self.use_result_button.clicked.connect(self.use_result_as_source)
        self.use_result_button.hide()
        row.addWidget(self.use_result_button)
        column.addWidget(context)
        self.preview_stack = QStackedWidget()
        self.empty_preview = QWidget()
        empty = QVBoxLayout(self.empty_preview)
        empty.setContentsMargins(50, 35, 50, 35)
        empty.addStretch(2)
        mark = QLabel()
        mark.setPixmap(icon("video", "#4f80c6", 76).pixmap(76, 76))
        mark.setAlignment(Qt.AlignCenter)
        empty.addWidget(mark)
        heading = _label("让每一帧，更清晰", "EmptyTitle")
        heading.setAlignment(Qt.AlignCenter)
        empty.addSpacing(15)
        empty.addWidget(heading)
        sub = _label("导入一段视频或一组图像，组合你的处理流程。", "Subtle", True)
        sub.setAlignment(Qt.AlignCenter)
        empty.addWidget(sub)
        empty.addSpacing(17)
        buttons = QHBoxLayout()
        buttons.addStretch()
        video = _button("导入视频", "import", "Primary")
        video.clicked.connect(self.import_video)
        buttons.addWidget(video)
        sequence = _button("图像序列", "image")
        sequence.clicked.connect(self.import_sequence)
        buttons.addWidget(sequence)
        buttons.addStretch()
        empty.addLayout(buttons)
        empty.addSpacing(32)
        capabilities = _label(
            "内容修复    去噪    超分辨率    插帧    自动上色", "Subtle", True
        )
        capabilities.setAlignment(Qt.AlignCenter)
        empty.addWidget(capabilities)
        empty.addStretch(3)
        self.preview = PreviewWorkbench(self.config, self)
        self.preview.error.connect(self._show_error)
        self.preview.status.connect(self.notify)
        self.preview.maskReady.connect(self._mask_ready)
        self.preview_stack.addWidget(self.empty_preview)
        self.preview_stack.addWidget(self.preview)
        column.addWidget(self.preview_stack, 1)
        self.setCentralWidget(center)

    def _dock(self, title, name, area, widget):
        dock = QDockWidget(title, self)
        dock.setObjectName(name)
        dock.setAllowedAreas(area)
        dock.setFeatures(QDockWidget.DockWidgetClosable | QDockWidget.DockWidgetMovable)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    def _build_library(self):
        panel = QWidget()
        panel.setObjectName("Panel")
        panel.setMinimumWidth(205)
        panel.setMaximumWidth(440)
        column = QVBoxLayout(panel)
        column.setContentsMargins(13, 13, 13, 14)
        column.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(_label("素材与结果", "Heading"))
        header.addStretch()
        self.asset_count = _label("0", "Badge")
        header.addWidget(self.asset_count)
        column.addLayout(header)
        self.asset_filter = QComboBox()
        self.asset_filter.addItem("全部素材", "all")
        self.asset_filter.addItem("原始素材", "source")
        self.asset_filter.addItem("处理结果", "result")
        self.asset_filter.currentIndexChanged.connect(self._filter_assets)
        column.addWidget(self.asset_filter)
        self.asset_list = QListWidget()
        self.asset_list.setItemDelegate(AssetDelegate(self.asset_list))
        self.asset_list.setObjectName("Assets")
        self.asset_list.setIconSize(QSize(176, 99))
        self.asset_list.setSpacing(4)
        self.asset_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.asset_list.setWordWrap(True)
        self.asset_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.asset_list.currentItemChanged.connect(self._asset_selected)
        self.asset_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.asset_list.customContextMenuRequested.connect(self._asset_menu)
        column.addWidget(self.asset_list, 1)
        self.asset_empty = _label(
            "导入的素材和处理结果\n会显示在这里。", "Subtle", True
        )
        self.asset_empty.setAlignment(Qt.AlignCenter)
        column.addWidget(self.asset_empty)
        column.addWidget(_rule())
        self.asset_name = _label("尚未选择素材", "Heading", True)
        column.addWidget(self.asset_name)
        self.metadata = _label("支持常见视频格式及图像序列", "Meta", True)
        self.metadata.setTextInteractionFlags(Qt.TextSelectableByMouse)
        column.addWidget(self.metadata)
        fps_row = QHBoxLayout()
        self.fps_label = _label("序列帧率", "Subtle")
        fps_row.addWidget(self.fps_label)
        self.sequence_fps = QDoubleSpinBox()
        self.sequence_fps.setRange(0.1, 1000)
        self.sequence_fps.setDecimals(3)
        self.sequence_fps.setValue(25)
        self.sequence_fps.setSuffix(" fps")
        self.sequence_fps.valueChanged.connect(self._fps_changed)
        fps_row.addWidget(self.sequence_fps, 1)
        column.addLayout(fps_row)
        self.fps_label.hide()
        self.sequence_fps.hide()
        self.open_asset_button = _button("打开所在目录", "folder")
        self.open_asset_button.clicked.connect(self.open_asset_folder)
        column.addWidget(self.open_asset_button)
        self.library_dock = self._dock(
            "素材库", "LibraryDock", Qt.LeftDockWidgetArea, panel
        )

    def _build_inspector(self):
        panel = QWidget()
        panel.setObjectName("Panel")
        panel.setMinimumWidth(305)
        panel.setMaximumWidth(520)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(16, 15, 16, 15)
        column.setSpacing(12)
        title = QHBoxLayout()
        title.addWidget(_label("处理步骤", "Heading"))
        title.addStretch()
        self.step_count = _label("0", "Badge")
        title.addWidget(self.step_count)
        column.addLayout(title)
        hint = _label("按顺序处理，可组合多个方法。", "Subtle", True)
        column.addWidget(hint)
        self.step_list = QListWidget()
        self.step_list.setItemDelegate(StepDelegate(self.step_list))
        self.step_list.setFixedHeight(105)
        self.step_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.step_list.setDragDropMode(QAbstractItemView.InternalMove)
        self.step_list.currentItemChanged.connect(self._step_selected)
        self.step_list.itemChanged.connect(self._step_toggled)
        self.step_list.model().rowsMoved.connect(self._steps_reordered)
        column.addWidget(self.step_list)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        add = _button("添加步骤", "plus")
        add.clicked.connect(self.choose_method)
        actions.addWidget(add, 1)
        for kind, tip, callback in [
            ("up", "向上移动步骤", lambda: self.move_step(-1)),
            ("down", "向下移动步骤", lambda: self.move_step(1)),
            ("close", "删除步骤", self.remove_step),
        ]:
            button = _button("", kind)
            button.setFixedWidth(31)
            button.setToolTip(tip)
            button.clicked.connect(callback)
            actions.addWidget(button)
        column.addLayout(actions)
        presets = QHBoxLayout()
        save = _button("保存流程", "save")
        save.clicked.connect(self.save_preset)
        load = _button("载入流程", "folder")
        load.clicked.connect(self.load_preset)
        presets.addWidget(save)
        presets.addWidget(load)
        column.addLayout(presets)
        column.addWidget(_rule())
        form_title = QHBoxLayout()
        self.parameter_title = _label("方法参数", "Heading")
        form_title.addWidget(self.parameter_title, 1)
        self.reset_params = _button("重置", "retry")
        self.reset_params.clicked.connect(self._reset_parameters)
        form_title.addWidget(self.reset_params)
        column.addLayout(form_title)
        self.method_description = _label("选择一个步骤查看参数。", "Subtle", True)
        column.addWidget(self.method_description)
        self.params_form = ParameterForm()
        self.params_form.valuesChanged.connect(self._parameters_changed)
        column.addWidget(self.params_form)
        self.mask_group = QWidget()
        mask_layout = QVBoxLayout(self.mask_group)
        mask_layout.setContentsMargins(0, 0, 0, 0)
        mask_layout.setSpacing(8)
        mask_layout.addWidget(_label("移除区域 · 掩码序列", "Subtle"))
        row = QHBoxLayout()
        self.mask_edit = QLineEdit()
        self.mask_edit.setPlaceholderText("在预览区编辑，或导入掩码目录")
        self.mask_edit.textChanged.connect(self._mask_path_changed)
        row.addWidget(self.mask_edit, 1)
        browse = _button("", "folder")
        browse.setToolTip("导入掩码序列")
        browse.clicked.connect(self.import_mask)
        row.addWidget(browse)
        mask_layout.addLayout(row)
        mask_layout.addWidget(
            _label(
                "白色或非零区域将被修复。掩码尺寸与帧数需和素材一致。", "Subtle", True
            )
        )
        column.addWidget(self.mask_group)
        self.mask_group.hide()
        column.addSpacing(5)
        column.addWidget(_rule())
        self.output_heading = _label("输出设置", "Heading")
        column.addWidget(self.output_heading)
        output_form = QFormLayout()
        output_form.setVerticalSpacing(11)
        output_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.output_format = QComboBox()
        self.output_format.addItem("MP4 视频 · H.264", "mp4")
        self.output_format.addItem("PNG 图像序列", "png")
        self.output_format.addItem("TIFF 图像序列", "tiff")
        self.output_format.currentIndexChanged.connect(self._format_changed)
        output_form.addRow("格式", self.output_format)
        self.crf = QSpinBox()
        self.crf.setRange(0, 51)
        self.crf.setValue(self.config.data["media"]["crf"])
        self.crf.setToolTip("数值越小画质越高，文件也越大。默认 18。")
        self.crf.valueChanged.connect(self._mark_dirty)
        output_form.addRow("画质 CRF", self.crf)
        self.preset = QComboBox()
        for label, value in [
            ("极速", "ultrafast"),
            ("快速", "fast"),
            ("均衡", "medium"),
            ("精细压缩", "slow"),
        ]:
            self.preset.addItem(label, value)
        self.preset.setCurrentIndex(
            self.preset.findData(self.config.data["media"]["preset"])
        )
        self.preset.currentIndexChanged.connect(self._mark_dirty)
        output_form.addRow("编码速度", self.preset)
        self.keep_audio = QCheckBox("保留原始音轨")
        self.keep_audio.setChecked(self.config.data["media"]["keep_audio"])
        self.keep_audio.toggled.connect(self._mark_dirty)
        output_form.addRow("", self.keep_audio)
        column.addLayout(output_form)
        destination = QHBoxLayout()
        self.output_path = QLineEdit()
        self.output_path.setPlaceholderText("自动命名，保存至 outputs")
        self.output_path.textChanged.connect(self._mark_dirty)
        destination.addWidget(self.output_path, 1)
        choose = _button("", "folder")
        choose.setToolTip("选择输出位置")
        choose.clicked.connect(self.choose_output)
        destination.addWidget(choose)
        column.addLayout(destination)
        self.output_note = _label(
            "留空时使用默认输出目录，并自动生成唯一文件名。", "Subtle", True
        )
        column.addWidget(self.output_note)
        self.hdr_note = _label(
            "HDR 步骤生成 16 位图像。MP4 仅为 SDR 预览；保留 16 位结果请选择 PNG 或 TIFF。",
            "Warning",
            True,
        )
        column.addWidget(self.hdr_note)
        self.hdr_note.hide()
        column.addStretch()
        scroll.setWidget(content)
        self.inspector_scroll = scroll
        outer.addWidget(scroll, 1)
        footer = QWidget()
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(16, 12, 16, 15)
        footer_layout.setSpacing(8)
        self.pipeline_summary = _label("导入素材后即可开始", "Subtle", True)
        footer_layout.addWidget(self.pipeline_summary)
        output_summary_row = QHBoxLayout()
        self.output_summary = _label("MP4 · 保留音轨 · 自动命名", "Subtle", True)
        output_summary_row.addWidget(self.output_summary, 1)
        edit_output = _button("设置", "settings")
        edit_output.setToolTip("定位输出设置")
        edit_output.clicked.connect(
            lambda: self.inspector_scroll.ensureWidgetVisible(self.output_heading, 0, 5)
        )
        output_summary_row.addWidget(edit_output)
        footer_layout.addLayout(output_summary_row)
        self.start_button = _button("开始处理", "play", "Primary")
        self.start_button.setMinimumHeight(43)
        self.start_button.clicked.connect(self.submit_job)
        footer_layout.addWidget(self.start_button)
        outer.addWidget(footer)
        self.inspector_dock = self._dock(
            "处理流程", "InspectorDock", Qt.RightDockWidgetArea, panel
        )

    def _build_queue(self):
        panel = QWidget()
        panel.setObjectName("Panel")
        column = QVBoxLayout(panel)
        column.setContentsMargins(13, 10, 13, 10)
        column.setSpacing(8)
        header = QHBoxLayout()
        self.queue_summary = _label("任务队列 · 暂无任务", "Heading")
        header.addWidget(self.queue_summary)
        header.addStretch()
        self.cancel_button = _button("取消", "stop")
        self.cancel_button.clicked.connect(self.cancel_selected_job)
        header.addWidget(self.cancel_button)
        self.retry_button = _button("重试", "retry")
        self.retry_button.clicked.connect(self.retry_selected_job)
        header.addWidget(self.retry_button)
        self.result_button = _button("查看结果", "video")
        self.result_button.clicked.connect(self.show_selected_result)
        header.addWidget(self.result_button)
        folder = _button("输出目录", "folder")
        folder.clicked.connect(self.open_job_folder)
        header.addWidget(folder)
        self.log_button = _button("日志", "queue")
        self.log_button.setCheckable(True)
        self.log_button.toggled.connect(self._toggle_log)
        header.addWidget(self.log_button)
        column.addLayout(header)
        splitter = QSplitter(Qt.Horizontal)
        self.job_table = QTableWidget(0, 5)
        self.job_table.setHorizontalHeaderLabels(
            ["素材 / 任务", "状态", "进度", "开始时间", "输出"]
        )
        self.job_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.job_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.job_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.job_table.setAlternatingRowColors(True)
        self.job_table.verticalHeader().hide()
        self.job_table.verticalHeader().setDefaultSectionSize(41)
        self.job_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.job_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeToContents
        )
        self.job_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.job_table.setColumnWidth(2, 160)
        self.job_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeToContents
        )
        self.job_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.job_table.itemSelectionChanged.connect(self._queue_selection_changed)
        self.job_table.cellDoubleClicked.connect(lambda *_: self.show_selected_result())
        splitter.addWidget(self.job_table)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(1800)
        self.log_view.setPlaceholderText("选择任务查看日志")
        self.log_view.setMinimumWidth(280)
        splitter.addWidget(self.log_view)
        splitter.setSizes([1000, 430])
        self.log_view.hide()
        column.addWidget(splitter, 1)
        self.queue_dock = self._dock(
            "任务队列", "QueueDock", Qt.BottomDockWidgetArea, panel
        )
        self.queue_dock.setMinimumHeight(170)
        self.queue_button.toggled.connect(self.queue_dock.setVisible)
        self.queue_dock.visibilityChanged.connect(self.queue_button.setChecked)

    def _build_view_menu(self):
        menu = QMenu(self)
        menu.addAction("打开工作区…", self.open_workspace)
        menu.addAction("工作区另存为…", lambda: self.save_workspace(True))
        menu.addSeparator()
        for dock in [self.library_dock, self.inspector_dock, self.queue_dock]:
            menu.addAction(dock.toggleViewAction())
        menu.addAction("恢复默认布局", self.reset_layout)
        self.view_button.setMenu(menu)

    def _build_status(self):
        self.statusBar().setSizeGripEnabled(True)
        self.status_label = _label("准备就绪", "Subtle")
        self.statusBar().addWidget(self.status_label, 1)
        self.device_label = _label(
            "设备 " + self.config.data["runtime"]["device"], "Subtle"
        )
        self.statusBar().addPermanentWidget(self.device_label)

    def _shortcuts(self):
        for key, callback in [
            ("Ctrl+O", self.import_video),
            ("Ctrl+Shift+O", self.import_sequence),
            ("Ctrl+S", self.save_workspace),
            ("Ctrl+Return", self.submit_job),
        ]:
            QShortcut(QKeySequence(key), self, activated=callback)

    def notify(self, text):
        if not self._closing:
            self.status_label.setText(str(text))

    def _show_error(self, text):
        if self._closing:
            return
        self.notify(str(text))
        QMessageBox.warning(self, "操作未完成", str(text))

    def import_video(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "导入视频",
            str(self.config.root / "data"),
            "视频文件 (*.mp4 *.mov *.mkv *.avi *.flv *.webm *.m4v *.mpeg *.mpg *.mts *.m2ts);;所有文件 (*)",
        )
        for path in paths:
            self.import_path(path)

    def import_sequence(self):
        path = QFileDialog.getExistingDirectory(
            self, "导入图像序列", str(self.config.root / "data")
        )
        if path:
            self.import_path(path)

    def import_path(self, path, role="source", source_path=None, select=True):
        path = str(Path(path).expanduser().resolve())
        self.notify("正在读取素材信息…")

        def inspect():
            info = self.service.inspect_media(path, None)
            return info, self._thumbnail(info)

        self._run_async(
            inspect,
            lambda result: self._finish_import(result, role, source_path, select),
        )

    @staticmethod
    def _thumbnail(info):
        try:
            import numpy as np
            from PIL import Image

            if info.kind == "sequence":
                from vies.methods.common import image_paths

                image = Image.open(image_paths(info.path)[0]).convert("RGB")
            else:
                import av

                with av.open(info.path) as container:
                    image = next(container.decode(video=0)).to_image()
                if info.rotation:
                    image = image.rotate(info.rotation, expand=True)
            image.thumbnail((192, 108), Image.Resampling.LANCZOS)
            array = np.ascontiguousarray(np.array(image))
            return QImage(
                array.data,
                array.shape[1],
                array.shape[0],
                array.strides[0],
                QImage.Format_RGB888,
            ).copy()
        except Exception:
            return None

    def _finish_import(self, result, role, source_path, select):
        info, thumbnail = result
        self._add_asset(info, role, source_path, thumbnail, select=select)
        self.notify("已导入 " + Path(info.path).name)

    def _add_asset(
        self,
        info,
        role="source",
        source_path=None,
        thumbnail=None,
        select=True,
        asset_id=None,
    ):
        for existing_id, asset in self.assets.items():
            if (
                asset["info"].path == info.path
                and asset["role"] == role
                and asset.get("source_path") == source_path
            ):
                if select:
                    self.asset_list.setCurrentItem(self._asset_item(existing_id))
                return existing_id
        asset_id = asset_id or uuid.uuid4().hex
        asset = {"id": asset_id, "info": info, "role": role, "source_path": source_path}
        self.assets[asset_id] = asset
        item = QListWidgetItem()
        item.setData(Qt.UserRole, asset_id)
        tag = (
            "处理结果"
            if role == "result"
            else ("图像序列" if info.kind == "sequence" else "视频素材")
        )
        item.setText(
            Path(info.path).name
            + "\n"
            + tag
            + "  ·  "
            + f"{info.width} × {info.height}"
            + "\n"
            + f"{info.rate:.3f}".rstrip("0").rstrip(".")
            + " fps  ·  "
            + _duration(info.duration)
        )
        item.setToolTip(info.path + "\n" + _media_summary(info))
        item.setSizeHint(QSize(190, 172))
        if thumbnail and not thumbnail.isNull():
            item.setIcon(QIcon(QPixmap.fromImage(thumbnail)))
        else:
            item.setIcon(
                icon("video" if info.kind == "video" else "image", "#587aa8", 64)
            )
        self.asset_list.addItem(item)
        self.asset_count.setText(str(len(self.assets)))
        self.asset_empty.setVisible(False)
        self._filter_assets()
        if select:
            self.asset_list.setCurrentItem(item)
        self._mark_dirty()
        return asset_id

    def _asset_item(self, asset_id):
        for i in range(self.asset_list.count()):
            item = self.asset_list.item(i)
            if item.data(Qt.UserRole) == asset_id:
                return item

    def _filter_assets(self, *_):
        current = self.asset_filter.currentData()
        for i in range(self.asset_list.count()):
            item = self.asset_list.item(i)
            asset = self.assets.get(item.data(Qt.UserRole))
            item.setHidden(
                bool(asset) and current != "all" and asset["role"] != current
            )

    def _asset_selected(self, item, previous=None):
        if not item:
            return
        asset_id = item.data(Qt.UserRole)
        if asset_id not in self.assets:
            return
        if self.active_asset in self.assets and self.active_asset != asset_id:
            previous_asset = self.assets[self.active_asset]
            previous_asset["mask_paths"] = {
                str(i): self.step_list.item(i).data(Qt.UserRole).get("mask_path")
                for i in range(self.step_list.count())
            }
        self.active_asset = asset_id
        asset = self.assets[asset_id]
        info = asset["info"]
        self.preview.pause()
        self.preview.release_models()
        self.step_list.blockSignals(True)
        for i in range(self.step_list.count()):
            step_item = self.step_list.item(i)
            step_data = step_item.data(Qt.UserRole)
            if self.methods[step_data["method_id"]].get("requires_mask"):
                step_data["mask_path"] = asset.get("mask_paths", {}).get(
                    str(i), asset.get("mask_path")
                )
                step_item.setData(Qt.UserRole, step_data)
        self.step_list.blockSignals(False)
        self._step_selected(self.step_list.currentItem())
        self.asset_name.setText(Path(info.path).name)
        frames = (
            "≈ "
            if info.kind == "video" and not getattr(info, "frame_count_exact", False)
            else ""
        ) + str(info.frame_count)
        self.metadata.setText(
            f"{info.width} × {info.height}\n{info.rate:.3f}".rstrip("0").rstrip(".")
            + " fps  ·  "
            + frames
            + " 帧\n"
            + _duration(info.duration)
            + "  ·  "
            + ("含音轨" if info.has_audio else "无音轨")
        )
        self.source_title.setText(Path(info.path).name)
        self.source_title.setToolTip(info.path)
        self.use_result_button.setVisible(asset["role"] == "result")
        self.sequence_fps.blockSignals(True)
        self.sequence_fps.setValue(info.rate)
        self.sequence_fps.blockSignals(False)
        self.sequence_fps.setVisible(info.kind == "sequence")
        self.fps_label.setVisible(info.kind == "sequence")
        self.preview_stack.setCurrentWidget(self.preview)
        original = next(
            (
                a["info"]
                for a in self.assets.values()
                if a["info"].path == asset.get("source_path")
            ),
            None,
        )
        if asset["role"] == "result" and original:
            self.preview.set_source(original)
            self.preview.set_result(info)
        else:
            self.preview.set_source(info)
            self.preview.set_result(None)
        self.preview.set_mask_editable(asset["role"] != "result")
        if asset.get("mask_path") and asset["role"] != "result":
            self.preview.set_mask_path(asset["mask_path"])
        self._update_start_state()
        self._mark_dirty()

    def _fps_changed(self, value):
        if not self.active_asset:
            return
        asset = self.assets[self.active_asset]
        info = asset["info"]
        if info.kind != "sequence":
            return
        asset["info"] = replace(info, fps=str(value), duration=info.frame_count / value)
        asset["mask_path"] = None
        asset["mask_paths"] = {}
        item = self._asset_item(self.active_asset)
        tag = "处理结果" if asset["role"] == "result" else "图像序列"
        updated = asset["info"]
        item.setText(
            Path(updated.path).name
            + "\n"
            + tag
            + "  ·  "
            + f"{updated.width} × {updated.height}"
            + "\n"
            + f"{updated.rate:.3f}".rstrip("0").rstrip(".")
            + " fps  ·  "
            + _duration(updated.duration)
        )
        item.setToolTip(updated.path + "\n" + _media_summary(updated))
        self._asset_selected(item)
        self._mark_dirty()
        self._update_start_state()

    def _asset_menu(self, point):
        item = self.asset_list.itemAt(point)
        if not item:
            return
        self.asset_list.setCurrentItem(item)
        menu = QMenu(self)
        menu.addAction("打开所在目录", self.open_asset_folder)
        if self.assets[item.data(Qt.UserRole)]["role"] == "result":
            menu.addAction("作为新素材继续处理", self.use_result_as_source)
        menu.addSeparator()
        menu.addAction("从工作区移除", self.remove_asset)
        menu.exec_(self.asset_list.viewport().mapToGlobal(point))

    def remove_asset(self):
        item = self.asset_list.currentItem()
        if not item:
            return
        asset_id = item.data(Qt.UserRole)
        self.assets.pop(asset_id, None)
        self.asset_list.takeItem(self.asset_list.row(item))
        self.asset_count.setText(str(len(self.assets)))
        self.asset_empty.setVisible(not self.assets)
        if not self.assets:
            self.active_asset = None
            self.preview.pause()
            self.preview.release_models()
            self.preview_stack.setCurrentWidget(self.empty_preview)
            self.asset_name.setText("尚未选择素材")
            self.metadata.setText("支持常见视频格式及图像序列")
            self.source_title.setText("画面预览")
            self.use_result_button.hide()
            self.sequence_fps.hide()
            self.fps_label.hide()
        self._update_start_state()
        self._mark_dirty()

    def use_result_as_source(self):
        if not self.active_asset:
            return
        asset = self.assets[self.active_asset]
        self._add_asset(asset["info"], "source", thumbnail=None, select=True)
        self.notify("当前结果已作为新素材，可继续添加处理步骤。")

    def open_asset_folder(self):
        if self.active_asset:
            path = Path(self.assets[self.active_asset]["info"].path)
            self._open_path(path if path.is_dir() else path.parent)

    def choose_method(self):
        picker = MethodPicker(self.methods, self)
        if picker.exec_() == QDialog.Accepted:
            self.add_step(picker.selected_method)

    def add_step(self, method_id, params=None, enabled=True, mask_path=None):
        if method_id not in self.methods:
            raise ValueError("未知方法：" + method_id)
        spec = self.methods[method_id]
        values = self.config.params(method_id, params or {})
        if (
            not mask_path
            and spec.get("requires_mask")
            and self.active_asset in self.assets
        ):
            mask_path = self.assets[self.active_asset].get("mask_path")
        data = {
            "method_id": method_id,
            "params": values,
            "enabled": enabled,
            "mask_path": mask_path,
        }
        item = QListWidgetItem(spec["name"] + "\n" + spec["category"])
        item.setData(Qt.UserRole, data)
        item.setFlags(
            item.flags()
            | Qt.ItemIsUserCheckable
            | Qt.ItemIsDragEnabled
            | Qt.ItemIsDropEnabled
        )
        item.setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        item.setSizeHint(QSize(200, 58))
        item.setToolTip(spec.get("description", ""))
        self.step_list.addItem(item)
        self.step_list.setCurrentItem(item)
        self._steps_changed()

    def steps(self):
        return [
            Step(**deepcopy(self.step_list.item(i).data(Qt.UserRole)))
            for i in range(self.step_list.count())
        ]

    def _step_selected(self, item, previous=None):
        if not item:
            self.parameter_title.setText("方法参数")
            self.method_description.setText("选择一个步骤查看参数。")
            self.params_form.set_schema({})
            self.mask_group.hide()
            self.reset_params.setEnabled(False)
            return
        data = item.data(Qt.UserRole)
        spec = self.methods[data["method_id"]]
        self.parameter_title.setText(spec["name"])
        self.method_description.setText(spec.get("description", ""))
        self.params_form.set_schema(spec.get("params", {}), data["params"])
        self.reset_params.setEnabled(bool(spec.get("params")))
        self.mask_group.setVisible(bool(spec.get("requires_mask")))
        self.mask_edit.blockSignals(True)
        self.mask_edit.setText(data.get("mask_path") or "")
        self.mask_edit.blockSignals(False)

    def _parameters_changed(self, values):
        item = self.step_list.currentItem()
        if item:
            data = item.data(Qt.UserRole)
            data["params"] = values
            item.setData(Qt.UserRole, data)
            self._steps_changed()

    def _reset_parameters(self):
        self.params_form.reset()

    def _step_toggled(self, item):
        data = item.data(Qt.UserRole)
        if not data:
            return
        enabled = item.checkState() == Qt.Checked
        if data["enabled"] != enabled:
            data["enabled"] = enabled
            self.step_list.blockSignals(True)
            item.setData(Qt.UserRole, data)
            self.step_list.blockSignals(False)
        self._steps_changed()

    def _steps_reordered(self, *_):
        self._steps_changed()

    def move_step(self, offset):
        row = self.step_list.currentRow()
        target = row + offset
        if 0 <= target < self.step_list.count():
            item = self.step_list.takeItem(row)
            self.step_list.insertItem(target, item)
            self.step_list.setCurrentRow(target)
            self._steps_changed()

    def remove_step(self):
        row = self.step_list.currentRow()
        if row >= 0:
            self.step_list.takeItem(row)
            self._steps_changed()

    def _steps_changed(self):
        self.step_count.setText(str(self.step_list.count()))
        self.step_list.setFixedHeight(
            min(184, max(92, self.step_list.count() * 64 + 10))
        )
        self.hdr_note.setVisible(
            any(
                self.methods[s.method_id].get("produces_hdr") and s.enabled
                for s in self.steps()
            )
        )
        self._update_start_state()
        self._mark_dirty()

    def _mask_path_changed(self, path):
        item = self.step_list.currentItem()
        if item:
            data = item.data(Qt.UserRole)
            data["mask_path"] = path.strip() or None
            item.setData(Qt.UserRole, data)
            if self.active_asset in self.assets:
                self.assets[self.active_asset]["mask_path"] = path.strip() or None
            self._mark_dirty()

    def import_mask(self):
        path = QFileDialog.getExistingDirectory(self, "导入逐帧掩码")
        if path:
            try:
                self.preview.set_mask_path(path)
                self.mask_edit.setText(path)
            except Exception as exc:
                self._show_error(str(exc))

    def _mask_ready(self, path):
        if self.active_asset in self.assets:
            self.assets[self.active_asset]["mask_path"] = path
        for i in range(self.step_list.count()):
            item = self.step_list.item(i)
            data = item.data(Qt.UserRole)
            if self.methods[data["method_id"]].get("requires_mask"):
                data["mask_path"] = path
                item.setData(Qt.UserRole, data)
        self._step_selected(self.step_list.currentItem())
        self.notify("掩码已准备完成，可开始内容修复。")
        self._mark_dirty()

    def _format_changed(self, *_):
        video = self.output_format.currentData() == "mp4"
        self.crf.setEnabled(video)
        self.preset.setEnabled(video)
        self.keep_audio.setEnabled(video)
        self.output_path.setPlaceholderText(
            "自动命名，保存至默认目录" if video else "新序列目录，留空时自动命名"
        )
        self.output_note.setText(
            "留空时自动生成唯一文件名，并保存至默认输出目录。"
            if video
            else "每一帧单独保存。序列目录附带帧率、时长和原音轨信息。"
        )
        self._mark_dirty()

    def choose_output(self):
        fmt = self.output_format.currentData()
        if fmt == "mp4":
            path, _ = QFileDialog.getSaveFileName(
                self,
                "保存视频",
                str(
                    self.config.resolve(self.config.data["runtime"]["outputs_dir"])
                    / "result.mp4"
                ),
                "MP4 视频 (*.mp4)",
            )
        else:
            parent = QFileDialog.getExistingDirectory(
                self,
                "选择序列的父目录",
                str(self.config.resolve(self.config.data["runtime"]["outputs_dir"])),
            )
            if not parent:
                return
            name, ok = QInputDialog.getText(
                self,
                "序列目录名",
                "新建目录名称",
                text="result-" + time.strftime("%Y%m%d-%H%M%S"),
            )
            if not ok or not name.strip():
                return
            if Path(name).name != name or name in (".", ".."):
                self._show_error("请输入单独的目录名称。")
                return
            path = str(Path(parent) / name)
        if path:
            self.output_path.setText(path)

    def _update_start_state(self):
        if not hasattr(self, "start_button"):
            return
        active = self.assets.get(self.active_asset)
        enabled = [s for s in self.steps() if s.enabled]
        self.start_button.setEnabled(bool(active) and not self._submitting)
        self.start_button.setText(
            "正在加入队列…"
            if self._submitting
            else ("开始处理" if enabled else "导出素材")
        )
        if not active:
            self.pipeline_summary.setText("导入素材后即可开始")
        else:
            self.pipeline_summary.setText(
                f"{len(enabled)} 个处理步骤  ·  " + Path(active["info"].path).name
                if enabled
                else "直接转换格式并保留画面时序"
            )

    def submit_job(self):
        if self._submitting or not self.active_asset:
            return
        asset = self.assets[self.active_asset]
        info = asset["info"]
        steps = self.steps()
        if asset["role"] == "result" and any(
            s.enabled and self.methods[s.method_id].get("requires_mask") for s in steps
        ):
            self._show_error("请先点击「作为新素材」，再为当前处理结果编辑掩码。")
            return
        for step in steps:
            if self.methods[step.method_id].get("requires_mask") and not step.mask_path:
                step.mask_path = self.preview.mask_path()
        output = OutputSpec(
            self.output_path.text().strip(),
            self.output_format.currentData(),
            self.keep_audio.isChecked(),
            self.crf.value(),
            self.preset.currentData(),
        )
        request = JobRequest(
            info.path,
            steps,
            output,
            fps=info.fps,
            device=self.config.data["runtime"]["device"],
            audio_source=getattr(info, "audio_source", None),
        )
        self.preview.pause()
        self.preview.release_models()
        self.preview.set_processing(True)
        self._submitting = True
        self._update_start_state()
        self.queue_dock.show()
        self.notify("正在校验素材与处理参数…")

        def done(job_id):
            self.notify("任务已加入队列")
            self._select_job(job_id)
            self._mark_dirty()

        def finished():
            self._submitting = False
            self.preview.set_processing(self.service.busy())
            self._update_start_state()

        self._run_async(
            lambda: self.service.submit_job(request), done, finished=finished
        )

    def _refresh_queue(self):
        if self._closing:
            return
        records = self.service.snapshot()
        active = sum(r["status"] not in TERMINAL for r in records)
        done = sum(r["status"] == "completed" for r in records)
        self.queue_summary.setText(
            f"任务队列 · {active} 项处理中 / 等待"
            if active
            else f"任务队列 · {len(records)} 项任务，{done} 项完成"
        )
        states = {
            "queued": "等待中",
            "waiting": "等待资源",
            "decode": "读取素材",
            "processing": "处理中",
            "encode": "导出中",
            "completed": "已完成",
            "failed": "失败",
            "cancelled": "已取消",
            "interrupted": "已中断",
        }
        colors = {
            "completed": "#88d5b0",
            "failed": "#f29f9f",
            "cancelled": "#8393aa",
            "interrupted": "#e5bd75",
        }
        for record in records:
            job_id = record["id"]
            if job_id not in self._job_rows:
                row = self.job_table.rowCount()
                self.job_table.insertRow(row)
                self._job_rows[job_id] = row
                for col in range(5):
                    self.job_table.setItem(row, col, QTableWidgetItem())
                self.job_table.item(row, 0).setData(Qt.UserRole, job_id)
                progress = QProgressBar()
                progress.setTextVisible(False)
                cell = QWidget()
                layout = QVBoxLayout(cell)
                layout.setContentsMargins(10, 13, 10, 13)
                layout.addWidget(progress)
                self.job_table.setCellWidget(row, 2, cell)
            row = self._job_rows[job_id]
            self.job_table.item(row, 0).setText(Path(record["source"]).name)
            self.job_table.item(row, 0).setToolTip(record["source"] + "\n" + job_id)
            status = record["status"]
            stage = states.get(status, status)
            message = record.get("error") or record.get("message", "")
            if status == "processing":
                stage = f'{record.get("step",1)}/{record.get("total",1)} · ' + message
            self.job_table.item(row, 1).setText(stage)
            self.job_table.item(row, 1).setForeground(
                QColor(colors.get(status, "#8fbaff"))
            )
            self.job_table.item(row, 1).setToolTip(message)
            progress = self.job_table.cellWidget(row, 2).findChild(QProgressBar)
            value = record.get("progress")
            if (
                status in ("decode", "processing", "encode", "waiting")
                and value is None
            ):
                progress.setRange(0, 0)
            else:
                progress.setRange(0, 1000)
                progress.setValue(
                    1000 if status == "completed" else int((value or 0) * 1000)
                )
            self.job_table.item(row, 3).setText(
                time.strftime("%H:%M:%S", time.localtime(record["created"]))
            )
            self.job_table.item(row, 4).setText(Path(record.get("output", "")).name)
            self.job_table.item(row, 4).setToolTip(record.get("output", ""))
        self._queue_selection_changed()

    def _on_job_event(self, event):
        if self._closing:
            return
        if event.type in ("queued", "stage", "completed", "failed", "cancelled"):
            self._refresh_queue()
            self.preview.set_processing(self._submitting or self.service.busy())
        if event.type == "completed":
            record = next(
                (r for r in self.service.snapshot() if r["id"] == event.job_id), None
            )
            if record:
                self._load_result(record, select=False)
            self.notify("处理完成：" + Path(event.payload["output"]).name)
        elif event.type == "failed":
            self.notify("任务失败：" + event.payload.get("error", "请查看日志"))
            self._select_job(event.job_id)
            self.log_button.setChecked(True)
        elif event.type == "stage":
            self.notify(event.payload.get("message", "正在处理"))

    def _selected_job(self):
        row = self.job_table.currentRow()
        if row < 0:
            return None
        item = self.job_table.item(row, 0)
        job_id = item.data(Qt.UserRole) if item else None
        return next((r for r in self.service.snapshot() if r["id"] == job_id), None)

    def _select_job(self, job_id):
        self._refresh_queue()
        if job_id in self._job_rows:
            self.job_table.selectRow(self._job_rows[job_id])

    def _queue_selection_changed(self):
        record = self._selected_job()
        status = record["status"] if record else None
        self.cancel_button.setEnabled(bool(record) and status not in TERMINAL)
        self.retry_button.setEnabled(bool(record) and status in TERMINAL)
        self.result_button.setEnabled(bool(record) and status == "completed")
        if record and self._log_job != record["id"]:
            self._log_job = record["id"]
            self._refresh_log()

    def cancel_selected_job(self):
        record = self._selected_job()
        if record:
            self.service.cancel_job(record["id"])
            self.notify("正在停止选中的任务…")

    def retry_selected_job(self):
        record = self._selected_job()
        if not record:
            return
        self.preview.pause()
        self.preview.release_models()
        self.preview.set_processing(True)
        self._run_async(
            lambda: self.service.retry_job(record["id"]),
            lambda job: self._select_job(job),
            finished=lambda: self.preview.set_processing(self.service.busy()),
        )

    def show_selected_result(self):
        record = self._selected_job()
        if record and record["status"] == "completed":
            self._load_result(record, select=True)

    def _load_result(self, record, select=False):
        path = record.get("output")
        if not path or not Path(path).exists():
            if select:
                self._show_error("结果文件已移动或不存在。")
            return
        self.import_path(path, "result", record["source"], select=select)
        self._shown_results.add(record["id"])

    def open_job_folder(self):
        record = self._selected_job()
        if record:
            path = Path(record.get("output") or record["directory"])
            self._open_path(path if path.is_dir() else path.parent)

    def _toggle_log(self, show):
        self.log_view.setVisible(show)
        self._refresh_log()

    def _refresh_log(self):
        if not hasattr(self, "log_view") or not self.log_view.isVisible():
            return
        record = self._selected_job()
        if not record:
            return
        parts = []
        if record.get("error"):
            parts.append(record["error"])
        directory = Path(record["directory"])
        for name in ["model.log", "worker.log"]:
            try:
                with (directory / name).open("rb") as file:
                    file.seek(0, 2)
                    size = file.tell()
                    file.seek(max(0, size - 60000))
                    text = file.read().decode("utf8", errors="replace")
                if text.strip():
                    parts.append(name + "\n" + text[-50000:])
            except OSError:
                pass
        text = "\n\n".join(parts) or record.get("message", "等待输出日志…")
        if self.log_view.toPlainText() != text:
            bar = self.log_view.verticalScrollBar()
            bottom = bar.value() >= bar.maximum() - 5
            old = bar.value()
            self.log_view.setPlainText(text)
            bar.setValue(bar.maximum() if bottom else old)

    def workspace_data(self):
        if self.active_asset in self.assets:
            self.assets[self.active_asset]["mask_paths"] = {
                str(i): self.step_list.item(i).data(Qt.UserRole).get("mask_path")
                for i in range(self.step_list.count())
            }
        return {
            "version": 1,
            "assets": [
                {
                    "id": a["id"],
                    "info": a["info"].to_dict(),
                    "role": a["role"],
                    "source_path": a.get("source_path"),
                    "mask_path": a.get("mask_path"),
                    "mask_paths": a.get("mask_paths", {}),
                }
                for a in self.assets.values()
            ],
            "active_asset": self.active_asset,
            "steps": [asdict(s) for s in self.steps()],
            "output": {
                "path": self.output_path.text(),
                "format": self.output_format.currentData(),
                "keep_audio": self.keep_audio.isChecked(),
                "crf": self.crf.value(),
                "preset": self.preset.currentData(),
            },
            "view": self.preview.view_state(),
            "geometry": bytes(self.saveGeometry().toBase64()).decode(),
            "dock_state": bytes(self.saveState().toBase64()).decode(),
            "workspace_file": (
                str(self._workspace_file) if self._workspace_file else None
            ),
        }

    def _mark_dirty(self, *_):
        if self._restoring or self._closing:
            return
        self._dirty = True
        self._refresh_output_summary()
        if hasattr(self, "save_timer"):
            self.save_timer.start()

    def _refresh_output_summary(self):
        if not hasattr(self, "output_summary"):
            return
        fmt = self.output_format.currentData()
        audio = "保留音轨" if self.keep_audio.isChecked() else "无音轨"
        path = self.output_path.text().strip()
        destination = (
            Path(path).name
            if path
            else Path(self.config.data["runtime"]["outputs_dir"]).name
        )
        if len(destination) > 24:
            destination = destination[:12] + "…" + destination[-10:]
        self.output_summary.setText(
            (f"MP4 · {audio}" if fmt == "mp4" else fmt.upper() + " 图像序列")
            + "\n保存至 "
            + destination
        )
        self.output_summary.setToolTip(
            path or str(self.config.resolve(self.config.data["runtime"]["outputs_dir"]))
        )

    def _autosave(self):
        if self._closing:
            return
        try:
            atomic_json(self.autosave_path, self.workspace_data())
        except OSError as exc:
            self.notify("自动保存失败：" + str(exc))

    def save_workspace(self, save_as=False):
        path = self._workspace_file
        if save_as or not path:
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "保存工作区",
                str(self.config.root / "workspace.vies.json"),
                "VIES 工作区 (*.vies.json);;JSON (*.json)",
            )
            if not selected:
                return
            path = Path(selected)
        self._workspace_file = Path(path)
        try:
            atomic_json(path, self.workspace_data())
            self._dirty = False
            self.workspace_title.setText(Path(path).stem)
            self.notify("工作区已保存")
            self._autosave()
        except OSError as exc:
            self._show_error(str(exc))

    def open_workspace(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开工作区",
            str(self.config.root),
            "VIES 工作区 (*.vies.json *.json)",
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text())
            self.restore_workspace(data)
            self._workspace_file = Path(path)
            self.workspace_title.setText(Path(path).stem)
            self._autosave()
        except Exception as exc:
            self._show_error("无法打开工作区：" + str(exc))

    def _restore_autosave(self):
        data = self._read_json(self.autosave_path, None)
        if data:
            try:
                self.restore_workspace(data)
            except Exception as exc:
                self.notify("工作区恢复失败：" + str(exc))

    def restore_workspace(self, data):
        if data.get("version") != 1:
            raise ValueError("不支持此工作区版本")
        steps = [Step(**s) for s in data.get("steps", [])]
        for step in steps:
            self.config.params(step.method_id, step.params)
        self._restoring = True
        self.asset_list.clear()
        self.assets = {}
        self.active_asset = None
        self.step_list.clear()
        self.preview.pause()
        self.preview.release_models()
        missing = []
        try:
            for entry in data.get("assets", []):
                info = MediaInfo(**entry["info"])
                if not Path(info.path).exists():
                    missing.append(Path(info.path).name)
                    continue
                self._add_asset(
                    info,
                    entry.get("role", "source"),
                    entry.get("source_path"),
                    select=False,
                    asset_id=entry.get("id"),
                )
                asset_id = entry["id"]
                self.assets[asset_id]["mask_path"] = entry.get("mask_path")
                self.assets[asset_id]["mask_paths"] = entry.get("mask_paths", {})
                self._run_async(
                    lambda media=info: self._thumbnail(media),
                    lambda thumb, aid=asset_id: self._set_thumbnail(aid, thumb),
                    error=lambda _: None,
                )
            for step in steps:
                self.add_step(step.method_id, step.params, step.enabled, step.mask_path)
            output = data.get("output", {})
            self.output_path.setText(output.get("path", ""))
            self.output_format.setCurrentIndex(
                max(0, self.output_format.findData(output.get("format", "mp4")))
            )
            self.keep_audio.setChecked(output.get("keep_audio", True))
            self.crf.setValue(output.get("crf", 18))
            self.preset.setCurrentIndex(
                max(0, self.preset.findData(output.get("preset", "medium")))
            )
            from PyQt5.QtCore import QByteArray

            if data.get("geometry"):
                self.restoreGeometry(QByteArray.fromBase64(data["geometry"].encode()))
            if data.get("dock_state"):
                self.restoreState(QByteArray.fromBase64(data["dock_state"].encode()))
            active = data.get("active_asset")
            item = self._asset_item(active)
            if item:
                self.asset_list.setCurrentItem(item)
            elif self.asset_list.count():
                self.asset_list.setCurrentRow(0)
            else:
                self.preview_stack.setCurrentWidget(self.empty_preview)
            self.preview.restore_view_state(data.get("view", {}))
            self._workspace_file = (
                Path(data["workspace_file"]) if data.get("workspace_file") else None
            )
            self.workspace_title.setText(
                self._workspace_file.stem if self._workspace_file else "未命名工作区"
            )
            self._dirty = False
        finally:
            self._restoring = False
        self._update_start_state()
        self.notify(
            "工作区已恢复" + ("；找不到 " + ", ".join(missing) if missing else "")
        )

    def _set_thumbnail(self, asset_id, image):
        item = self._asset_item(asset_id)
        if item and image and not image.isNull():
            item.setIcon(QIcon(QPixmap.fromImage(image)))

    def save_preset(self):
        if not self.step_list.count():
            self.notify("先添加处理步骤，再保存流程。")
            return
        directory = self.state_dir / "presets"
        directory.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "保存处理流程",
            str(directory / "my-workflow.json"),
            "处理流程 (*.json)",
        )
        if path:
            data = [asdict(s) for s in self.steps()]
            for step in data:
                step["mask_path"] = None
            try:
                atomic_json(path, {"version": 1, "steps": data})
                self.notify("处理流程已保存")
            except OSError as exc:
                self._show_error(str(exc))

    def load_preset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "载入处理流程", str(self.state_dir / "presets"), "处理流程 (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text())
            steps = [Step(**s) for s in data["steps"]]
            for step in steps:
                self.config.params(step.method_id, step.params)
            self.step_list.clear()
            for step in steps:
                self.add_step(step.method_id, step.params, step.enabled, step.mask_path)
            self._steps_changed()
            self.notify("处理流程已载入")
        except Exception as exc:
            self._show_error("无法载入流程：" + str(exc))

    def show_settings(self):
        dialog = SettingsDialog(self.config, self.preferences, self)
        if dialog.exec_() != QDialog.Accepted:
            return
        preferences = dialog.values()
        try:
            atomic_json(self.preference_path, preferences)
        except OSError as exc:
            self._show_error(str(exc))
            return
        self.preferences = preferences
        for key in ("device", "outputs_dir", "threads"):
            self.config.data["runtime"][key] = preferences[key]
        self.device_label.setText("设备 " + preferences["device"])
        self.notify("设置已保存；缓存相关设置将在下次启动生效。")

    def reset_layout(self):
        for dock in [self.library_dock, self.inspector_dock, self.queue_dock]:
            dock.show()
        self.resizeDocks(
            [self.library_dock, self.inspector_dock], [235, 340], Qt.Horizontal
        )
        self.resizeDocks([self.queue_dock], [205], Qt.Vertical)
        self._mark_dirty()

    @staticmethod
    def _open_path(path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))

    def closeEvent(self, event):
        if self.service.busy():
            answer = QMessageBox.question(
                self,
                "仍有任务正在运行",
                "关闭工作台会取消正在运行和等待中的任务。是否取消任务并退出？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        if self._submitting or self._tasks:
            # Short imports finish before shutdown; submissions must not outlive
            # the owned backend queue and become orphan processes.
            self.pool.waitForDone(3000)
            if self._submitting:
                self.notify("正在提交任务，请稍后再关闭。")
                event.ignore()
                return
        self._autosave()
        self._closing = True
        self.queue_timer.stop()
        self.log_timer.stop()
        self.save_timer.stop()
        self.preview.shutdown()
        self.service.close(cancel=True)
        event.accept()
