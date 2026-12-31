#!/usr/bin/env python3
"""Small helpers shared by the DroneDEM GUI tabs."""

from __future__ import annotations

import ctypes
import re
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


def run_slug(name: str) -> str:
    """Folder-safe name for a reconstruction run."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("._-")
    return slug or "survey"


class KeepAwake:
    """Stop the computer sleeping during a long reconstruction."""

    def __init__(self):
        self._process = None
        self._windows = False

    def start(self):
        self.stop()
        if sys.platform == "darwin":
            self._process = subprocess.Popen(
                ["caffeinate", "-dims"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
            self._windows = True

    def stop(self):
        if self._process is not None:
            self._process.terminate()
            self._process = None
        if self._windows:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            self._windows = False


class ZoomPanView(QGraphicsView):
    """Image view with wheel zoom, drag pan, and optional click reporting."""

    clicked = Signal(float, float)

    def __init__(self, parent=None, clickable=False, placeholder=""):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = None
        self._clickable = clickable
        self._press = None
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setBackgroundBrush(Qt.white)
        self.setMinimumSize(400, 300)
        if placeholder:
            self.show_message(placeholder)

    def show_message(self, message):
        self._scene.clear()
        self._item = None
        self.resetTransform()
        if message:
            self._scene.addText(message)

    def set_pixmap(self, pixmap, fit=True):
        self._scene.clear()
        self._item = QGraphicsPixmapItem(pixmap)
        self._scene.addItem(self._item)
        self._scene.setSceneRect(self._item.boundingRect())
        if fit:
            self.resetTransform()
            self.fitInView(self._item, Qt.KeepAspectRatio)

    def image_size(self):
        if self._item is None:
            return None
        rect = self._item.boundingRect()
        return rect.width(), rect.height()

    def wheelEvent(self, event):
        if self._item is None:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event):
        self._press = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if not self._clickable or self._item is None or self._press is None:
            return
        delta = event.position() - self._press
        if abs(delta.x()) > 4 or abs(delta.y()) > 4:
            return
        scene_pos = self.mapToScene(event.position().toPoint())
        if self._item.boundingRect().contains(scene_pos):
            self.clicked.emit(scene_pos.x(), scene_pos.y())


def existing_run(runs_dir: Path, preferred: str | None = None) -> Path | None:
    """Return the finished run for this project name, if it exists."""
    if not preferred:
        return None
    runs_dir = Path(runs_dir).expanduser()
    path = runs_dir / run_slug(preferred)
    if path.is_dir() and ((path / "results").is_dir() or (path / "check.json").exists()):
        return path
    return None


# One look for every push button in the app.
BUTTON_STYLE = """
QLineEdit[field="true"] {
    border: 1px solid #c9ced3; border-radius: 5px; padding: 0 9px; min-height: 28px;
    background: white; color: #2b333b;
    selection-background-color: #2f6fb3; selection-color: white;
}
QLineEdit[field="true"]:focus { border-color: #2f6fb3; }
QLineEdit[field="true"]:disabled { background: #f4f5f6; color: #a0a6ac; border-color: #e0e3e6; }
QPushButton {
    background: #f4f5f6; color: #2b333b; border: 1px solid #c9ced3; border-radius: 5px;
    padding: 0 14px; min-height: 28px; min-width: 44px; font-size: 13px;
}
QPushButton:hover { background: #e9ecef; }
QPushButton:pressed { background: #dde1e5; }
QPushButton:focus { border-color: #2f6fb3; }
QPushButton:disabled { background: #f4f5f6; color: #a0a6ac; border-color: #e0e3e6; }
QPushButton[primary="true"], QDialogButtonBox QPushButton:default,
QMessageBox QPushButton:default {
    background: #2f6fb3; color: white; border: 1px solid #2f6fb3; font-weight: 600;
}
QPushButton[primary="true"]:hover, QDialogButtonBox QPushButton:default:hover,
QMessageBox QPushButton:default:hover { background: #285f9a; border-color: #285f9a; }
QPushButton[primary="true"]:pressed, QDialogButtonBox QPushButton:default:pressed,
QMessageBox QPushButton:default:pressed { background: #225285; border-color: #225285; }
QPushButton[primary="true"]:disabled, QDialogButtonBox QPushButton:default:disabled {
    background: #b9c6d4; border-color: #b9c6d4; color: white;
}
QPushButton[compact="true"] { padding: 0 8px; min-width: 0; }
QPushButton#statusButton { min-height: 20px; padding: 0 10px; font-size: 12px; }
QPushButton::menu-indicator { image: none; width: 0; }
"""
BUTTON_SPACING = 8


def apply_button_style():
    """Give every push button in the running app the shared look."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is not None and BUTTON_STYLE not in app.styleSheet():
        app.setStyleSheet(app.styleSheet() + BUTTON_STYLE)


def make_primary(button):
    """Mark the main action of a tab or window."""
    from PySide6.QtCore import Qt
    button.setProperty("primary", True)
    if button.testAttribute(Qt.WA_WState_Polished):
        button.style().unpolish(button)
        button.style().polish(button)
    return button


def button_row(*buttons):
    """A left-aligned row of buttons that keep their natural width."""
    from PySide6.QtWidgets import QHBoxLayout
    row = QHBoxLayout()
    row.setContentsMargins(0, 6, 0, 6)
    row.setSpacing(BUTTON_SPACING)
    for button in buttons:
        button.ensurePolished()
        row.addWidget(button)
    row.addStretch(1)
    return row


def equal_widths(*buttons):
    """Give a group of buttons the width of the widest one."""
    for button in buttons:
        button.ensurePolished()
    # A style sheet min-width would override setMinimumWidth, so set it there.
    width = max(button.fontMetrics().horizontalAdvance(button.text()) for button in buttons) + 2
    for button in buttons:
        floor = 0 if button.property("compact") else 44
        button.setStyleSheet(f"QPushButton {{ min-width: {max(width, floor)}px; }}")


def match_fields(*widgets):
    """Give text fields the height of the buttons beside them.

    Pass the neighbouring buttons too, so macOS lines them up exactly.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLineEdit
    for widget in widgets:
        if isinstance(widget, QLineEdit):
            widget.setProperty("field", True)
        widget.setAttribute(Qt.WA_LayoutUsesWidgetRect)
