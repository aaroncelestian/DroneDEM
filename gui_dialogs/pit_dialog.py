#!/usr/bin/env python3
"""Let the user click pits and trenches on the map, then write the lat/long figures."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QMessageBox, QPushButton, QVBoxLayout)

from gui_dialogs.transect_dialog import _hillshade
from gui_support import ZoomPanView
from pit_map import build_pit_map, load_pits


class PitMap(ZoomPanView):
    """Hillshade that reports map coordinates for each click."""

    map_clicked = Signal(float, float)

    def __init__(self):
        super().__init__(clickable=True, placeholder="Open a finished run to place pits.")
        self.setMinimumSize(640, 480)
        self.base = None
        self.extent = None
        self.pits = []
        self.clicked.connect(self._on_image_click)

    def load_surface(self, path):
        image, extent = _hillshade(path)
        height, width, _ = image.shape
        qimage = QImage(image.data, width, height, width * 3, QImage.Format_RGB888).copy()
        self.base = QPixmap.fromImage(qimage)
        self.extent = extent
        self.redraw(fit=True)

    def set_pits(self, pits):
        self.pits = list(pits)
        self.redraw()

    def redraw(self, fit=False):
        if self.base is None:
            return
        pixmap = QPixmap(self.base)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        for pit in self.pits:
            color = QColor("#7b2cbf") if pit.get("kind") == "trench" else QColor("#d62728")
            painter.setPen(QPen(color, 3))
            painter.setBrush(color)
            x, y = self._to_pixel((pit["x"], pit["y"]), pixmap)
            painter.drawEllipse(x - 6, y - 6, 12, 12)
            painter.drawText(x + 8, y - 6, pit["name"])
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


class PitDialog(QDialog):
    """Collect pit locations, then write the latitude/longitude maps."""

    def __init__(self, run, parent=None):
        super().__init__(parent)
        self.run = Path(run)
        self.pits = load_pits(self.run)
        self.setWindowTitle("Pit map")
        self.resize(1100, 760)
        layout = QVBoxLayout(self)
        self.hint = QLabel(
            "Click each pit or trench on the map. Scroll to zoom and drag to pan.")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

        row = QHBoxLayout()
        row.addWidget(QLabel("Surface:"))
        self.surface = QComboBox()
        self.surface.addItem("Surface", "dsm_filled")
        self.surface.addItem("Bare ground", "dtm_filled")
        self.surface.currentIndexChanged.connect(self.load_surface)
        row.addWidget(self.surface)
        row.addWidget(QLabel("Kind:"))
        self.kind = QComboBox()
        self.kind.addItem("Pit", "pit")
        self.kind.addItem("Trench", "trench")
        row.addWidget(self.kind)
        row.addWidget(QLabel("Name:"))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("P1")
        row.addWidget(self.name_edit)
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self.remove_selected)
        row.addWidget(remove)
        row.addStretch()
        layout.addLayout(row)

        body = QHBoxLayout()
        self.canvas = PitMap()
        self.canvas.map_clicked.connect(self.on_click)
        body.addWidget(self.canvas, 1)
        self.list = QListWidget()
        self.list.setMinimumWidth(220)
        body.addWidget(self.list)
        layout.addLayout(body, 1)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        draw = QPushButton("Make pit map")
        draw.clicked.connect(self.draw)
        draw.setDefault(True)
        buttons.addWidget(cancel)
        buttons.addWidget(draw)
        layout.addLayout(buttons)
        self.refresh_list()
        self.load_surface()

    def surface_path(self):
        return self.run / "results" / f"{self.surface.currentData()}.tif"

    def load_surface(self):
        path = self.surface_path()
        if not path.exists():
            self.hint.setText(f"{path.name} is not in this run.")
            return
        self.canvas.load_surface(path)
        self.canvas.set_pits(self.pits)

    def refresh_list(self):
        self.list.clear()
        for pit in self.pits:
            self.list.addItem(f"{pit['name']} ({pit.get('kind', 'pit')})")
        self.canvas.set_pits(self.pits)
        if not self.name_edit.text().strip():
            prefix = "T" if self.kind.currentData() == "trench" else "P"
            self.name_edit.setPlaceholderText(f"{prefix}{len(self.pits) + 1}")

    def on_click(self, easting, northing):
        kind = self.kind.currentData()
        prefix = "T" if kind == "trench" else "P"
        name = self.name_edit.text().strip() or f"{prefix}{len(self.pits) + 1}"
        self.pits.append({"name": name, "kind": kind, "x": easting, "y": northing})
        self.name_edit.clear()
        self.refresh_list()

    def remove_selected(self):
        row = self.list.currentRow()
        if row < 0:
            return
        del self.pits[row]
        self.refresh_list()

    def draw(self):
        if not self.pits:
            QMessageBox.warning(self, "Pit map", "Click at least one pit on the map first.")
            return
        try:
            build_pit_map(self.run, self.pits)
        except Exception as error:
            QMessageBox.critical(self, "Pit map", str(error))
            return
        self.accept()
