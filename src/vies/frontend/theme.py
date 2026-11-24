"""Shared visual tokens for the desktop workbench."""

from PyQt5.QtGui import QPalette, QColor, QFont

STYLESHEET = """
QMainWindow, QDialog { background: #10141c; color: #e7edf7; }
QWidget { color: #d8e1ef; font-size: 13px; }
QWidget#Panel { background: #171d28; }
QWidget#TopBar { background: #111720; border-bottom: 1px solid #2a3241; }
QLabel#Brand { color: #eef5ff; font-size: 23px; font-weight: 700; letter-spacing: 3px; }
QLabel#BrandSub { color: #8191aa; font-size: 12px; }
QLabel#Heading { color: #eff4fc; font-size: 15px; font-weight: 600; }
QLabel#Subtle, QLabel#Meta { color: #8998af; }
QLabel#Eyebrow { color: #71839f; font-size: 10px; font-weight: 600; letter-spacing: 2px; }
QLabel#EmptyTitle { color: #cbd6e9; font-size: 16px; font-weight: 600; }
QLabel#Badge { background: #22334d; color: #86b8ff; border-radius: 9px; padding: 2px 8px; font-size: 11px; }
QLabel#Warning { color: #e6bc75; background: #30291d; border: 1px solid #55452c; border-radius: 6px; padding: 8px; }
QLabel#Notification { color: #a5c7ff; background: #1d2c42; border-radius: 5px; padding: 7px 11px; }
QPushButton, QToolButton { background: #222b3a; color: #cbd7e9; border: 1px solid #354156; border-radius: 6px; padding: 7px 11px; }
QPushButton:hover, QToolButton:hover { background: #2c3850; border-color: #526a8e; color: white; }
QPushButton:pressed, QToolButton:pressed { background: #34466a; }
QPushButton:disabled, QToolButton:disabled { background: #1c2330; color: #546279; border-color: #2b3443; }
QPushButton#Primary, QToolButton#Primary { background: #3678ed; border: 1px solid #4a89fa; color: #fff; font-weight: 600; }
QPushButton#Primary:hover, QToolButton#Primary:hover { background: #4a8aff; border-color: #73a6ff; }
QPushButton#Primary:disabled { background: #243a59; color: #7992b9; border-color: #314c72; }
QPushButton#Quiet, QToolButton#Quiet { background: transparent; border: 1px solid transparent; }
QPushButton#Quiet:hover, QToolButton#Quiet:hover { background: #243044; border-color: #354660; }
QPushButton#Danger { color: #ffadad; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: #101722; border: 1px solid #354156; border-radius: 5px; padding: 6px 8px; selection-background-color: #3266b0; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border: 1px solid #4c89f5; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled { color: #617087; background: #161c27; }
QComboBox { padding-right: 22px; }
QComboBox::drop-down { width: 22px; border: none; }
QComboBox QAbstractItemView { background: #1e2838; border: 1px solid #445571; selection-background-color: #2d507c; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width: 16px; background: #202b3c; border: none; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid #4c5d75; background: #111925; border-radius: 4px; }
QCheckBox::indicator:checked { background: #3c80f3; border: 1px solid #7caafb; }
QCheckBox::indicator:disabled { background: #1b2637; border-color: #334258; }
QListWidget, QTreeWidget, QTableWidget { background: #151c27; border: none; outline: 0; alternate-background-color: #192230; selection-background-color: #233e62; }
QListWidget::item { margin: 3px 0; padding: 8px; border-radius: 6px; border: 1px solid transparent; }
QListWidget::item:selected { background: #213c60; border: 1px solid #3e6ea4; }
QListWidget::item:hover { background: #202d42; }
QTreeWidget::item { padding: 8px 4px; border-bottom: 1px solid #253044; }
QTreeWidget::item:selected { background: #26466f; }
QTableWidget::item { padding: 7px 9px; border-bottom: 1px solid #263246; }
QTableWidget::item:selected { background: #223c5b; }
QHeaderView::section { background: #1a2433; color: #8da0bc; border: none; border-bottom: 1px solid #2f3d52; padding: 8px 10px; text-align: left; font-size: 11px; }
QTextEdit, QPlainTextEdit { background: #101720; color: #a8bad4; border: 1px solid #2d394c; border-radius: 5px; padding: 7px; selection-background-color: #2a5180; }
QProgressBar { border: none; border-radius: 3px; background: #273348; color: #cfdef2; text-align: center; min-height: 7px; max-height: 14px; }
QProgressBar::chunk { background: #4b8df5; border-radius: 3px; }
QTabWidget::pane { border: none; background: #171e2a; }
QTabBar::tab { background: transparent; color: #8d9db5; padding: 10px 18px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #e9f1ff; border-bottom: 2px solid #5795ff; background: #1c293d; }
QTabBar::tab:hover { color: #c7dfff; }
QDockWidget { titlebar-close-icon: none; titlebar-normal-icon: none; }
QDockWidget::title { padding: 9px 12px; background: #1b2432; color: #c0cfe5; border-bottom: 1px solid #2d394b; }
QDockWidget::close-button, QDockWidget::float-button { background: transparent; padding: 2px; }
QMainWindow::separator { background: #101620; width: 5px; height: 5px; }
QMainWindow::separator:hover, QSplitter::handle:hover { background: #3a69a8; }
QSplitter::handle { background: #101620; width: 5px; height: 5px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: #161e2b; width: 7px; margin: 1px; }
QScrollBar::handle:vertical { background: #3b4b63; border-radius: 3px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: #59779c; }
QScrollBar:horizontal { background: #161e2b; height: 7px; margin: 1px; }
QScrollBar::handle:horizontal { background: #3b4b63; border-radius: 3px; min-width: 28px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QSlider::groove:horizontal { height: 4px; background: #34425a; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #4f8bf0; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; height: 12px; background: #d0e3ff; border: 2px solid #3979df; margin: -5px 0; border-radius: 7px; }
QMenu { background: #1b2637; border: 1px solid #40516c; padding: 5px; }
QMenu::item { padding: 8px 25px 8px 12px; border-radius: 4px; }
QMenu::item:selected { background: #2e4b73; }
QMenu::separator { height: 1px; background: #36445a; margin: 4px; }
QToolTip { background: #26364d; color: #e8f2ff; border: 1px solid #547096; padding: 5px; }
QStatusBar { background: #101720; color: #7d91ae; border-top: 1px solid #263349; }
QStatusBar::item { border: none; }
QFrame#Rule { background: #2c374a; max-height: 1px; border: none; }
QGroupBox { border: 1px solid #334058; border-radius: 6px; margin-top: 12px; padding-top: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #9bb0ce; }
"""


def apply_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in [
        (QPalette.Window, "#10141c"),
        (QPalette.WindowText, "#d8e1ef"),
        (QPalette.Base, "#141c29"),
        (QPalette.AlternateBase, "#1b2637"),
        (QPalette.Text, "#d8e1ef"),
        (QPalette.Button, "#243044"),
        (QPalette.ButtonText, "#d8e1ef"),
        (QPalette.Highlight, "#3267a9"),
        (QPalette.HighlightedText, "#ffffff"),
        (QPalette.ToolTipBase, "#26364d"),
        (QPalette.ToolTipText, "#e8f2ff"),
    ]:
        palette.setColor(role, QColor(color))
    app.setPalette(palette)
    app.setFont(QFont("Noto Sans CJK SC", 10))
    app.setStyleSheet(STYLESHEET)
