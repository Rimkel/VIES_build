"""Qt entry point. The backend and CLI can be imported without this module."""

import sys
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from .theme import apply_theme
from .window import MainWindow


def run(config):
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("VIES")
    app.setOrganizationName("VIES")
    app.setApplicationDisplayName("VIES 视频处理工作台")
    apply_theme(app)
    window = MainWindow(config)
    window.show()
    app._vies_window = window
    return app.exec_()
