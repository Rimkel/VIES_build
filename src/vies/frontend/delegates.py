"""Compact, legible cards for source media and ordered processing steps."""

from PyQt5.QtCore import Qt, QRect, QRectF, QSize, QEvent
from PyQt5.QtGui import QColor, QPen, QFont
from PyQt5.QtWidgets import QStyledItemDelegate, QStyle


class AssetDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(painter.Antialiasing)
        rect = option.rect.adjusted(1, 3, -1, -3)
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        painter.setPen(
            QPen(
                QColor("#4678ad" if selected else "#2c3b52" if hover else "#283246"), 1
            )
        )
        painter.setBrush(
            QColor("#203b5e" if selected else "#1c2a3e" if hover else "#192230")
        )
        painter.drawRoundedRect(QRectF(rect), 7, 7)
        image_rect = QRect(rect.x() + 9, rect.y() + 9, rect.width() - 18, 92)
        painter.fillRect(image_rect, QColor("#0c131e"))
        pix = index.data(Qt.DecorationRole).pixmap(
            QSize(image_rect.width() * 2, image_rect.height() * 2)
        )
        if not pix.isNull():
            size = pix.size()
            size.scale(image_rect.size(), Qt.KeepAspectRatio)
            dest = QRect(0, 0, size.width(), size.height())
            dest.moveCenter(image_rect.center())
            painter.drawPixmap(dest, pix)
        lines = index.data(Qt.DisplayRole).split("\n")
        x = rect.x() + 10
        width = rect.width() - 20
        y = rect.y() + 111
        font = QFont(option.font)
        font.setBold(True)
        font.setPixelSize(12)
        painter.setFont(font)
        painter.setPen(QColor("#e0eafa"))
        painter.drawText(
            QRect(x, y, width, 18),
            Qt.AlignVCenter,
            painter.fontMetrics().elidedText(lines[0], Qt.ElideMiddle, width),
        )
        font.setBold(False)
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(QColor("#91a8c7"))
        for i, text in enumerate(lines[1:3]):
            painter.drawText(
                QRect(x, y + 20 + i * 16, width, 16),
                Qt.AlignVCenter,
                painter.fontMetrics().elidedText(text, Qt.ElideRight, width),
            )
        painter.restore()

    def sizeHint(self, option, index):
        return QSize(190, 172)


class StepDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(painter.Antialiasing)
        rect = option.rect.adjusted(1, 3, -1, -3)
        selected = bool(option.state & QStyle.State_Selected)
        painter.setPen(QPen(QColor("#426c9c" if selected else "#2e394b"), 1))
        painter.setBrush(QColor("#213b5e" if selected else "#1b2534"))
        painter.drawRoundedRect(QRectF(rect), 6, 6)
        checked = index.data(Qt.CheckStateRole) == Qt.Checked
        check = QRect(rect.x() + 10, rect.y() + 20, 14, 14)
        painter.setPen(QPen(QColor("#76a7ef" if checked else "#60738f"), 1))
        painter.setBrush(QColor("#3a78de" if checked else "#151e2c"))
        painter.drawRoundedRect(QRectF(check), 3, 3)
        if checked:
            painter.setPen(QPen(QColor("#ffffff"), 1.5))
            painter.drawLine(
                check.x() + 3, check.y() + 7, check.x() + 6, check.y() + 10
            )
            painter.drawLine(
                check.x() + 6, check.y() + 10, check.x() + 11, check.y() + 4
            )
        lines = index.data(Qt.DisplayRole).split("\n")
        font = QFont(option.font)
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#dfeafa" if checked else "#7b8ba4"))
        x = rect.x() + 34
        width = rect.width() - 45
        painter.drawText(
            QRect(x, rect.y() + 7, width, 20),
            Qt.AlignVCenter,
            painter.fontMetrics().elidedText(
                f"{index.row()+1:02d}  " + lines[0], Qt.ElideRight, width
            ),
        )
        font.setBold(False)
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(QColor("#8ea5c5"))
        painter.drawText(
            QRect(x, rect.y() + 29, width, 17),
            Qt.AlignVCenter,
            lines[1] if len(lines) > 1 else "",
        )
        painter.restore()

    def editorEvent(self, event, model, option, index):
        if (
            event.type() == QEvent.MouseButtonRelease
            and event.button() == Qt.LeftButton
            and event.pos().x() - option.rect.x() < 32
        ):
            model.setData(
                index,
                (
                    Qt.Unchecked
                    if index.data(Qt.CheckStateRole) == Qt.Checked
                    else Qt.Checked
                ),
                Qt.CheckStateRole,
            )
            return True
        return super().editorEvent(event, model, option, index)

    def sizeHint(self, option, index):
        return QSize(200, 58)
