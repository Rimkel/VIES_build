"""Configuration-driven forms: adding a method never requires UI changes."""

from copy import deepcopy
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QLabel,
    QSpinBox,
    QDoubleSpinBox,
    QComboBox,
    QCheckBox,
    QLineEdit,
    QToolButton,
    QPushButton,
    QDialog,
    QTreeWidget,
    QTreeWidgetItem,
    QDialogButtonBox,
    QFileDialog,
    QSizePolicy,
)
from .icons import icon


class ParameterForm(QWidget):
    valuesChanged = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.schema = {}
        self.widgets = {}
        self._loading = False
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(12)

    def set_schema(self, schema, values=None):
        self._loading = True
        while self.layout_.count():
            item = self.layout_.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        self.schema = deepcopy(schema)
        self.widgets = {}
        values = values or {}
        normal = QWidget()
        normal.setAutoFillBackground(False)
        normal_form = QFormLayout(normal)
        normal_form.setContentsMargins(0, 0, 0, 0)
        normal_form.setHorizontalSpacing(10)
        normal_form.setVerticalSpacing(12)
        normal_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        advanced = QWidget()
        advanced_form = QFormLayout(advanced)
        advanced_form.setContentsMargins(0, 0, 0, 0)
        advanced_form.setHorizontalSpacing(10)
        advanced_form.setVerticalSpacing(12)
        advanced_form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        for key, spec in schema.items():
            kind = spec["type"]
            value = values.get(key, spec["default"])
            if kind == "bool":
                widget = QCheckBox()
                widget.setChecked(value)
                widget.toggled.connect(self._changed)
            elif kind == "choice":
                widget = QComboBox()
                for choice in spec["choices"]:
                    widget.addItem(str(choice), choice)
                widget.setCurrentIndex(max(0, widget.findData(value)))
                widget.currentIndexChanged.connect(self._changed)
            elif kind in ("int", "float"):
                widget = QSpinBox() if kind == "int" else QDoubleSpinBox()
                widget.setRange(
                    spec.get("min", -2147483647 if kind == "int" else -1e9),
                    spec.get("max", 2147483647 if kind == "int" else 1e9),
                )
                if kind == "float":
                    widget.setDecimals(spec.get("decimals", 3))
                widget.setSingleStep(spec.get("step", 1 if kind == "int" else 0.05))
                widget.setValue(value)
                if spec.get("unit"):
                    widget.setSuffix(" " + spec["unit"])
                widget.valueChanged.connect(self._changed)
            else:
                widget = QLineEdit(str(value))
                widget.textChanged.connect(self._changed)
            widget.setObjectName("param_" + key)
            widget.setToolTip(spec.get("help", ""))
            widget.setMinimumWidth(105)
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            label = QLabel(spec.get("label", key))
            label.setToolTip(spec.get("help", ""))
            label.setWordWrap(True)
            (advanced_form if spec.get("advanced") else normal_form).addRow(
                label, widget
            )
            self.widgets[key] = widget
        if normal_form.rowCount():
            self.layout_.addWidget(normal)
        else:
            normal.deleteLater()
        if advanced_form.rowCount():
            toggle = QToolButton()
            toggle.setText("高级参数")
            toggle.setCheckable(True)
            toggle.setArrowType(Qt.RightArrow)
            toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            toggle.setObjectName("Quiet")
            advanced.setVisible(False)
            toggle.toggled.connect(
                lambda checked: (
                    advanced.setVisible(checked),
                    toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow),
                )
            )
            self.layout_.addWidget(toggle)
            self.layout_.addWidget(advanced)
        else:
            advanced.deleteLater()
        if not schema:
            label = QLabel("此方法使用固定的推理参数。")
            label.setObjectName("Subtle")
            label.setWordWrap(True)
            self.layout_.addWidget(label)
        self._loading = False

    def values(self):
        result = {}
        for key, w in self.widgets.items():
            if isinstance(w, QCheckBox):
                value = w.isChecked()
            elif isinstance(w, QComboBox):
                value = w.currentData()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                value = w.value()
            else:
                value = w.text()
            result[key] = value
        return result

    def _changed(self, *_):
        if not self._loading:
            self.valuesChanged.emit(self.values())

    def reset(self):
        self.set_schema(self.schema)
        self.valuesChanged.emit(self.values())


class MethodPicker(QDialog):
    def __init__(self, methods, parent=None):
        super().__init__(parent)
        self.methods = methods
        self.selected_method = None
        self.setWindowTitle("添加处理步骤")
        self.resize(620, 540)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        title = QLabel("选择视频处理方法")
        title.setObjectName("Heading")
        layout.addWidget(title)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索方法名称、功能或分类…")
        self.search.addAction(icon("search"), QLineEdit.LeadingPosition)
        layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setIndentation(18)
        layout.addWidget(self.tree, 1)
        categories = {}
        for mid, spec in methods.items():
            category = spec["category"]
            if category not in categories:
                parent_item = QTreeWidgetItem([category])
                parent_item.setFlags(Qt.ItemIsEnabled)
                parent_item.setForeground(0, Qt.lightGray)
                self.tree.addTopLevelItem(parent_item)
                categories[category] = parent_item
            item = QTreeWidgetItem(
                [spec["name"] + "  ·  " + spec.get("description", "")]
            )
            item.setData(0, Qt.UserRole, mid)
            item.setToolTip(0, spec.get("description", ""))
            categories[category].addChild(item)
        self.tree.expandAll()
        self.search.textChanged.connect(self._filter)
        self.tree.itemDoubleClicked.connect(lambda item, _: self._accept())
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        buttons.button(QDialogButtonBox.Ok).setText("添加步骤")
        buttons.button(QDialogButtonBox.Ok).setObjectName("Primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _filter(self, text):
        text = text.casefold().strip()
        for n in range(self.tree.topLevelItemCount()):
            category = self.tree.topLevelItem(n)
            count = 0
            for i in range(category.childCount()):
                child = category.child(i)
                show = text in (category.text(0) + " " + child.text(0)).casefold()
                child.setHidden(not show)
                count += show
            category.setHidden(not count)

    def _accept(self):
        item = self.tree.currentItem()
        if item and item.data(0, Qt.UserRole):
            self.selected_method = item.data(0, Qt.UserRole)
            self.accept()
