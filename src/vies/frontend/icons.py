"""Small in-project SVG icon set; no platform icon theme dependency."""

from PyQt5.QtCore import QByteArray, Qt
from PyQt5.QtGui import QIcon, QPixmap, QPainter
from PyQt5.QtSvg import QSvgRenderer

PATHS = {
    "import": '<path d="M12 3v12m-4-4 4 4 4-4M4 15v5h16v-5"/>',
    "folder": '<path d="M3 7h7l2-3h8v16H3z"/>',
    "save": '<path d="M4 3h13l3 3v15H4zM8 3v7h8V3M8 21v-7h8v7"/>',
    "settings": '<path d="m9 3-1 3-3 1-2 3 2 2-1 4 3 2 3-1 3 3 3-1 1-3 4-1v-4l-3-2-1-4-4-1-2 2z"/><circle cx="12" cy="12" r="3"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "close": '<path d="m6 6 12 12M6 18 18 6"/>',
    "up": '<path d="m6 15 6-6 6 6"/>',
    "down": '<path d="m6 9 6 6 6-6"/>',
    "play": '<path d="m8 4 12 8-12 8z"/>',
    "pause": '<path d="M8 5v14M16 5v14"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2"/>',
    "retry": '<path d="M4 9a8 8 0 1 1 0 7M4 3v6h6"/>',
    "queue": '<path d="M9 6h11M9 12h11M9 18h11M3 6h1M3 12h1M3 18h1"/>',
    "video": '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="m10 8 6 4-6 4z"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8" cy="8" r="1.5"/><path d="m3 17 6-6 4 4 3-3 5 5"/>',
    "check": '<path d="m5 12 4 4L19 6"/>',
    "external": '<path d="M13 3h8v8m0-8L10 14M9 5H4v15h15v-5"/>',
    "mask": '<path d="M4 5h16v7c0 5-8 9-8 9s-8-4-8-9zM8 10h2m4 0h2M8 15c2 2 6 2 8 0"/>',
    "search": '<circle cx="10" cy="10" r="6"/><path d="m15 15 6 6"/>',
    "layout": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M8 3v18M16 3v18M8 16h8"/>',
    "copy": '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M16 8V3H3v13h5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7v1"/>',
}


def icon(name, color="#a9b6ca", size=20):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">{PATHS.get(name,PATHS["video"])}</svg>'
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)
