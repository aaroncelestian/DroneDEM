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
