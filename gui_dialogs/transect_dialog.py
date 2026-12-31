#!/usr/bin/env python3
"""Let the user click the start and end of elevation profiles on the map."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib_config  # noqa: F401
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QVBoxLayout)

from gui_support import BUTTON_SPACING, ZoomPanView, make_primary
from topo_transects import build_user_transects


COLORS = ("#d62728", "#7b2cbf", "#111111", "#e8590c")


def _hillshade(path, max_width=1000):
    import rasterio
    from matplotlib.colors import LightSource

    with rasterio.open(path) as src:
        factor = max(1, round(src.width / max_width))
        shape = (max(1, src.height // factor), max(1, src.width // factor))
        data = src.read(1, masked=True, out_shape=shape).astype("float64").filled(np.nan)
        bounds = src.bounds
    low, high = np.nanpercentile(data, [1, 99])
    shade = LightSource(315, 45).hillshade(np.where(np.isfinite(data), data, low), vert_exag=2)
    import matplotlib.pyplot as plt
    rgb = plt.get_cmap("terrain")(plt.Normalize(low, high)(data))[..., :3]
    rgb = np.clip(rgb * (0.35 + 0.85 * shade[..., None]), 0, 1)
    rgb[~np.isfinite(data)] = 1
    image = (rgb * 255).astype(np.uint8)
    return image, (bounds.left, bounds.right, bounds.bottom, bounds.top)


class ProfileMap(ZoomPanView):
    """Hillshade that reports map coordinates for each click."""

    map_clicked = Signal(float, float)

    def __init__(self):
        super().__init__(clickable=True, placeholder="Open a finished run to place profiles.")
        self.setMinimumSize(640, 480)
        self.base = None
        self.extent = None
        self.lines = []
        self.pending = None
        self.clicked.connect(self._on_image_click)

    def load_surface(self, path):
        image, extent = _hillshade(path)
        height, width, _ = image.shape
        qimage = QImage(image.data, width, height, width * 3, QImage.Format_RGB888).copy()
        self.base = QPixmap.fromImage(qimage)
        self.extent = extent
        self.redraw(fit=True)

    def set_lines(self, lines, pending=None):
        self.lines = list(lines)
        self.pending = pending
        self.redraw()

    def redraw(self, fit=False):
        if self.base is None:
            return
        pixmap = QPixmap(self.base)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        for index, line in enumerate(self.lines):
            color = QColor(COLORS[index % len(COLORS)])
            pen = QPen(color, 3)
            painter.setPen(pen)
            start = self._to_pixel(line["start"], pixmap)
            end = self._to_pixel(line["end"], pixmap)
            painter.drawLine(*start, *end)
            painter.setBrush(color)
            painter.drawEllipse(start[0] - 5, start[1] - 5, 10, 10)
            painter.drawText(start[0] + 8, start[1] - 6, line["name"])
        if self.pending is not None:
            painter.setPen(QPen(QColor("#111111"), 2))
            painter.setBrush(QColor("#111111"))
            point = self._to_pixel(self.pending, pixmap)
            painter.drawEllipse(point[0] - 5, point[1] - 5, 10, 10)
        painter.end()
        self.set_pixmap(pixmap, fit=fit)

    def _to_pixel(self, xy, pixmap):
        left, right, bottom, top = self.extent
        x = (xy[0] - left) / (right - left) * pixmap.width()
        y = (top - xy[1]) / (top - bottom) * pixmap.height()
        return int(x), int(y)

    def _to_map(self, x, y):
        size = self.image_size()
        left, right, bottom, top = self.extent
        easting = left + x / size[0] * (right - left)
        northing = top - y / size[1] * (top - bottom)
        return easting, northing

    def _on_image_click(self, x, y):
        if self.extent is None or self.image_size() is None:
            return
        self.map_clicked.emit(*self._to_map(x, y))


class TransectDialog(QDialog):
    """Collect profile lines, then write the elevation figure."""

    def __init__(self, run, parent=None):
        super().__init__(parent)
        self.run = Path(run)
        self.lines = []
        self.pending = None
        self.setWindowTitle("Elevation profiles")
        self.resize(1100, 760)
        layout = QVBoxLayout(self)
        self.hint = QLabel(
            "Click the start of a profile, then click the end. Scroll to zoom and drag to pan.")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        row = QHBoxLayout()
        row.addWidget(QLabel("Surface:"))
        self.surface = QComboBox()
        self.surface.addItem("Surface", "dsm_filled")
        self.surface.addItem("Bare ground", "dtm_filled")
        self.surface.currentIndexChanged.connect(self.load_surface)
        row.addWidget(self.surface)
        row.addWidget(QLabel("Name:"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("T1")
        row.addWidget(self.name_edit)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_selected)
        row.addStretch()
        layout.addLayout(row)

        body = QHBoxLayout()
        self.canvas = ProfileMap()
        self.canvas.map_clicked.connect(self.on_click)
        body.addWidget(self.canvas, 1)
        self.list = QListWidget()
        self.list.setMinimumWidth(220)
        side = QVBoxLayout()
        side.setSpacing(BUTTON_SPACING)
        side.addWidget(self.list, 1)
        side.addWidget(remove)
        body.addLayout(side)
        layout.addLayout(body, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(BUTTON_SPACING)
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        draw = make_primary(QPushButton("Draw profiles"))
        draw.clicked.connect(self.draw)
        draw.setDefault(True)
        buttons.addWidget(cancel)
        buttons.addWidget(draw)
        layout.addLayout(buttons)
        self.load_saved()
        self.load_surface()

    def surface_path(self):
        return self.run / "results" / f"{self.surface.currentData()}.tif"

    def load_surface(self):
        path = self.surface_path()
        if not path.exists():
            self.hint.setText(f"{path.name} is not in this run.")
            return
        self.canvas.load_surface(path)
        self.canvas.set_lines(self.lines, self.pending)

    def load_saved(self):
        path = self.run / "products" / "transects.json"
        if not path.exists():
            return
        saved = json.loads(path.read_text())
        self.lines = saved.get("lines", [])
        index = self.surface.findData(saved.get("surface", "dsm_filled"))
        if index >= 0:
            self.surface.setCurrentIndex(index)
        self.refresh_list()

    def refresh_list(self):
        self.list.clear()
        for line in self.lines:
            self.list.addItem(line["name"])
        self.canvas.set_lines(self.lines, self.pending)
        if not self.name_edit.text().strip():
            self.name_edit.setPlaceholderText(f"T{len(self.lines) + 1}")

    def on_click(self, easting, northing):
        if self.pending is None:
            self.pending = [easting, northing]
            self.hint.setText("Click the end of the profile.")
            self.canvas.set_lines(self.lines, self.pending)
            return
        name = self.name_edit.text().strip() or f"T{len(self.lines) + 1}"
        self.lines.append({"name": name, "start": self.pending, "end": [easting, northing]})
        self.pending = None
        self.name_edit.clear()
        self.hint.setText("Click the start of the next profile, or draw these profiles.")
        self.refresh_list()

    def remove_selected(self):
        row = self.list.currentRow()
        if row < 0:
            return
        del self.lines[row]
        self.refresh_list()

    def draw(self):
        if not self.lines:
            QMessageBox.warning(self, "Profiles", "Click a start and an end on the map first.")
            return
        try:
            build_user_transects(self.run, self.lines, self.surface.currentData())
        except Exception as error:
            QMessageBox.critical(self, "Profiles", str(error))
            return
        self.accept()
